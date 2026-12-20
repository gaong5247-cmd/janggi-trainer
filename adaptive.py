# SPDX-License-Identifier: GPL-3.0-or-later
"""Quality-aware self-play and selective FSF reanalysis, compatible with JSONL v1."""
import math
import random
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from common import index, stable_softmax, wdl, save_rows, load_rows


def teacher_target(row):
    return row.get("source")=="fsf" or row.get("target_source")=="fsf_reanalysis"


def policy_weight(row, legacy_weight=1.0):
    if teacher_target(row):
        return 1.0
    return float(row.get("policy_weight", legacy_weight))


def search_groups(active, cheap, deep, fraction, rng):
    """Independent per-position sampling; no extra work when disabled."""
    groups=defaultdict(list)
    for i,g in enumerate(active):
        budget=deep if deep>cheap and rng.random()<fraction else cheap
        groups[budget].append((i,g))
    return groups


def priority(r):
    """Heuristic uncertainty + surprising game result, not a calibrated error."""
    p=[float(x[1]) for x in r["policy"]]
    entropy=-sum(x*math.log(x) for x in p if x>0)/math.log(max(2,len(r["legal"])))
    outcome=r["wdl"][0]-r["wdl"][2]
    value=r.get("search_value")
    surprise=abs(float(value)-outcome)/2 if value is not None else 0
    return entropy+surprise+(1-policy_weight(r,.25))*.25


def select_positions(rows, limit, seed):
    """Round-robin games; combine ranked uncertain positions and random coverage."""
    rng=random.Random(seed);groups=defaultdict(list);seen=set()
    for i,r in enumerate(rows):
        if teacher_target(r):continue
        key=(r["fen"],tuple(r["history"]),tuple(sorted(r["legal"])))
        if key in seen:continue
        seen.add(key);groups[r["game"]].append(i)
    games=list(groups);rng.shuffle(games)
    for g in games:
        # 25% random exploration; rest prioritised, without duplicate samples.
        ranked=sorted(groups[g],key=lambda i:priority(rows[i]),reverse=True)
        randomized=list(groups[g]);rng.shuffle(randomized)
        picked=set();order=[];ranked=deque(ranked);randomized=deque(randomized)
        while len(order)<len(groups[g]):
            q=randomized if rng.random()<.25 else ranked
            while q and q[0] in picked:q.popleft()
            if not q:q=ranked if q is randomized else randomized
            while q and q[0] in picked:q.popleft()
            if not q:break
            i=q.popleft();picked.add(i);order.append(i)
        groups[g]=deque(order)
    result=[];cycle=deque(games)
    while cycle and len(result)<limit:
        g=cycle.popleft();result.append(groups[g].popleft())
        if groups[g]:cycle.append(g)
    return result


def replay_position(r, inspect):
    """Legacy rows lack full history: reanalyse FEN only if legality matches."""
    fen=r.get("start_fen",r["fen"]);moves=r.get("full_history",[])
    cur,legal,end=inspect(fen,moves)
    if end is not None or cur.split()[0:2]!=r["fen"].split()[0:2] or set(map(index,legal))!=set(r["legal"]):
        return None
    return fen,moves


def reanalyse_one(r, fsf, fen, moves, nodes, temperature, value_mix):
    best,pvs=fsf.analyse(fen,moves,nodes)
    legal=set(r["legal"])
    candidates={p["move"]:p for p in pvs if index(p["move"]) in legal}
    if best not in candidates:
        best,pvs=fsf.analyse_single(fen,moves,max(2000,nodes*2))
        candidates={p["move"]:p for p in pvs if index(p["move"]) in legal}
    if best not in candidates:return None
    def quality(p):
        score=p["score"]
        return score if p["kind"]=="cp" else (1 if score>0 else -1)*(10000-min(1000,abs(score)))
    ps=list(candidates.values());probs=stable_softmax([quality(p) for p in ps],temperature)
    score=candidates[best];target=wdl(score["score"],score["kind"]=="mate")
    result=dict(r)
    result.update(policy=[[index(p["move"]),q] for p,q in zip(ps,probs)],
                  wdl=[(1-value_mix)*x+value_mix*y for x,y in zip(r["wdl"],target)],
                  target_source="fsf_reanalysis",policy_weight=1.,reanalysis_nodes=nodes,
                  original_wdl=r["wdl"])
    return result


def reanalyse(a, validate, inspect, Teacher):
    if Path(a.out).exists():raise FileExistsError(a.out)
    rows=[validate(r) for r in load_rows(a.data)]
    candidates=select_positions(rows,min(len(rows),a.positions),a.seed)
    jobs=[]
    for i in candidates:
        try:pos=replay_position(rows[i],inspect)
        except (ValueError,RuntimeError):pos=None
        if pos is not None:jobs.append((i,*pos))
    workers=min(a.workers,len(jobs))
    if not workers:raise RuntimeError("no compatible reanalysis positions")
    chunks=[jobs[k::workers] for k in range(workers)]
    def process(chunk):
        out=[]
        with Teacher(a.fsf,a.threads,a.multipv,a.hash_mb,a.evalfile) as engine:
            for i,fen,moves in chunk:
                result=reanalyse_one(rows[i],engine,fen,moves,a.nodes,a.temperature,a.value_mix)
                if result is not None:out.append((i,validate(result)))
        return out
    done=0
    print(f"reanalysis input={len(rows)} selected={len(candidates)} compatible={len(jobs)} workers={workers}",flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for results in pool.map(process,chunks):
            for i,r in results:rows[i]=r
            done+=len(results)
            print(f"reanalysed={done}/{len(jobs)}",flush=True)
    if not done:raise RuntimeError("FSF returned no usable PVs")
    save_rows(a.out,rows)
    print(f"saved {len(rows)} rows, reanalysed={done}; use this file instead of original",flush=True)


def strict_teacher_mix(rows, fraction, rng, limit=0, reanalysis_share=.55):
    """Largest feasible sample close to requested ratio, without replacement.

    Unlike legacy mixing, this can reduce either pool when the other one is
    scarce. Relabelled self-play counts as teacher data. Train/validation must
    already be separated by game before calling.
    """
    if not 0<=fraction<1 or limit<0 or not 0<=reanalysis_share<=1:
        raise ValueError("invalid strict mixture")
    teacher=[r for r in rows if teacher_target(r)]
    own=[r for r in rows if not teacher_target(r)]
    if not own or (fraction>0 and not teacher):
        raise ValueError("strict mixture needs self-play and, for nonzero ratio, teacher rows")
    lo,hi=0,min(len(rows),limit or len(rows))
    while lo<hi:
        n=(lo+hi+1)//2
        nt=round(n*fraction)
        if nt<=len(teacher) and n-nt<=len(own):lo=n
        else:hi=n-1
    n=lo;nt=round(n*fraction);no=n-nt
    if not no or (fraction>0 and not nt):
        raise ValueError("not enough data for the requested teacher fraction")
    fresh=[r for r in teacher if r.get("target_source")=="fsf_reanalysis"]
    old=[r for r in teacher if r.get("target_source")!="fsf_reanalysis"]
    nf=max(nt-len(old),min(len(fresh),nt,round(nt*reanalysis_share)))
    result=rng.sample(own,no)+rng.sample(fresh,nf)+rng.sample(old,nt-nf)
    rng.shuffle(result)
    return result
