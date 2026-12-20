# SPDX-License-Identifier: GPL-3.0-or-later
"""Teacher -> supervised checkpoint -> paired arena -> independent self-play."""
import argparse,json,random,math,os,hashlib,shutil,uuid,time,multiprocessing,traceback
from concurrent.futures import ProcessPoolExecutor, FIRST_COMPLETED, wait
from multiprocessing.util import Finalize
from pathlib import Path
import numpy as np
from common import *
from rules import inspect,random_opening
from clients import Teacher,Engine
from viewer import LiveViewer, game_view, default_watch
from adaptive import teacher_target, policy_weight, search_groups, reanalyse, strict_teacher_mix
from arena_batch import paired_openings, batched_pairs, evidence, sequential_decision

def row(game,current,moves,legal,policy,target,source):
    return dict(format=1,variant=VARIANT,game=game,fen=current,history=list(moves[-4:]),
                legal=[index(m) for m in legal],policy=[[index(m),float(p)] for m,p in policy],
                wdl=target,source=source)

def cpu_count():
    if hasattr(os,"process_cpu_count"):
        n=os.process_cpu_count()
        if n:return n
    if hasattr(os,"sched_getaffinity"):return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1

def teacher_workers(requested,threads,remaining,cpus=None):
    available=cpu_count() if cpus is None else cpus
    workers=requested or max(1,available//threads)
    # Windows ProcessPoolExecutor has a 61-process platform limit.
    if os.name=="nt":workers=min(workers,61)
    return max(1,min(workers,remaining)),available

def play_teacher_game(fsf,a,rng,game_id,rows,limit,stop=None):
    fsf.newgame();fen=start_fen(rng);moves=random_opening(fen,rng,rng.randrange(0,7))
    missing=0;reason="ply limit"
    for _ in range(a.max_plies):
        if stop is not None and stop.is_set():reason="cancelled";break
        current,legal,end=inspect(fen,moves)
        if end is not None:reason="terminal position";break
        best,pvs=fsf.analyse(fen,moves,a.nodes)
        if best not in legal:raise RuntimeError(f"FSF/pyffish rules mismatch: {best} not in {legal}")
        bymove={p["move"]:p for p in pvs if p["move"] in legal}
        if best not in bymove:
            retry_best,retry_pvs=fsf.analyse_single(fen,moves,max(2000,a.nodes*4))
            if retry_best not in legal:raise RuntimeError(f"FSF/pyffish rules mismatch on retry: {retry_best} not in {legal}")
            retry_map={p["move"]:p for p in retry_pvs if p["move"] in legal}
            if retry_best in retry_map:best,bymove=retry_best,retry_map
            else:missing+=1;moves.append(best);continue
        def quality(p):
            return p["score"] if p["kind"]=="cp" else (1 if p["score"]>0 else -1)*(10000-min(1000,abs(p["score"])))
        candidates=list(bymove.values())
        probs=stable_softmax([quality(p) for p in candidates],a.temperature)
        score=bymove[best]
        rows.append(row(game_id,current,moves,legal,[(p["move"],q) for p,q in zip(candidates,probs)],wdl(score["score"],score["kind"]=="mate"),"fsf"))
        if len(rows)>=limit:reason="target reached";break
        moves.append(rng.choices([p["move"] for p in candidates],probs)[0] if rng.random()<.20 else best)
    return missing,reason

_FSF=None
_STOP=None
def init_teacher_worker(a,stop):
    # One long-lived process-local FSF instance and pyffish rule state.
    global _FSF,_STOP
    _STOP=stop
    _FSF=Teacher(a.fsf,a.threads,a.multipv,a.hash_mb,a.evalfile)
    Finalize(None,_FSF.close,exitpriority=10)

def teacher_game_task(a,seed,game_id,limit):
    rows=[]
    try:
        missing,reason=play_teacher_game(_FSF,a,random.Random(seed),game_id,rows,limit,_STOP)
        return rows,missing,reason,None
    except Exception:
        return rows,0,"error",traceback.format_exc()

def recover_teacher_snapshot(out,rows,target):
    staged=out.with_name(out.name+".tmp")
    if not staged.exists():return rows
    try:
        # A complete, validated snapshot must extend the primary data exactly.
        with staged.open("rb") as f:
            f.seek(0,os.SEEK_END)
            if f.tell()==0:return rows
            f.seek(-1,os.SEEK_END)
            if f.read(1)!=b"\n":raise ValueError("incomplete snapshot")
        recovered=[validate_row(r) for r in load_rows([staged])]
        if len(recovered)>target or recovered[:len(rows)]!=rows or any(r["source"]!="fsf" for r in recovered):
            raise ValueError("snapshot does not match current teacher run")
    except (ValueError,KeyError,TypeError) as exc:
        print(f"ignoring invalid recovery snapshot {staged}: {exc}",flush=True)
        return rows
    if len(recovered)>len(rows):
        replace_with_retry(staged,out)
        print(f"recovered {len(recovered)-len(rows)} extra teacher rows from staged snapshot",flush=True)
        return recovered
    return rows

def teacher_data(a):
    out=Path(a.out);resume=getattr(a,"resume_data",False);rows=[]
    if resume:
        if out.exists():rows=[validate_row(r) for r in load_rows([out])]
        if any(r["source"]!="fsf" for r in rows):raise ValueError("resume-data requires an FSF teacher dataset")
        if len(rows)>a.positions:raise ValueError("existing dataset exceeds requested position count")
        rows=recover_teacher_snapshot(out,rows,a.positions)
        print(f"resuming {len(rows)}/{a.positions} teacher rows",flush=True)
    if len(rows)==a.positions:
        print(f"teacher target already reached: {out}",flush=True);return
    initial=len(rows);rng=random.Random(a.seed+initial);run=uuid.uuid4().hex
    max_empty=getattr(a,"max_empty_games",12);empty_streak=0;last_saved=initial
    workers,available=teacher_workers(getattr(a,"workers",1),a.threads,a.positions-initial)
    print(f"teacher CPU workers={workers}, FSF threads/worker={a.threads}, logical CPUs={available}, configured search threads={workers*a.threads}, hash/worker={a.hash_mb} MiB",flush=True)
    if workers*a.threads>available:print("warning: requested search threads exceed available logical CPUs",flush=True)
    started=time.monotonic()
    def record(game,delta,missing,reason):
        nonlocal empty_streak,last_saved
        if delta==0:
            empty_streak+=1
            print(f"teacher game={game} skipped (no exact PV; {reason}; missing={missing}; consecutive={empty_streak}/{max_empty}) positions={len(rows)}/{a.positions}",flush=True)
            if empty_streak>=max_empty:raise RuntimeError("too many consecutive empty teacher games; check FSF compatibility, node budget and MultiPV")
        else:
            empty_streak=0;save_rows(out,rows);last_saved=len(rows)
            speed=(len(rows)-initial)/max(.001,time.monotonic()-started)
            print(f"teacher game={game} positions={len(rows)}/{a.positions} (+{delta}, checkpoint saved, {speed:.1f} pos/s, missing={missing})",flush=True)
    try:
        if workers==1:
            with Teacher(a.fsf,a.threads,a.multipv,a.hash_mb,a.evalfile) as fsf:
                game=0
                while len(rows)<a.positions:
                    game+=1;before=len(rows)
                    missing,reason=play_teacher_game(fsf,a,rng,f"{run}:{game}",rows,a.positions)
                    record(game,len(rows)-before,missing,reason)
        else:
            # Spawn everywhere: matches Windows and avoids inheriting native
            # pyffish threads/state. Only the parent owns the output file.
            ctx=multiprocessing.get_context("spawn");stop=ctx.Event()
            game=0;pending={}
            worker_args=argparse.Namespace(**{k:v for k,v in vars(a).items() if k!="func"})
            # Avoid a BLAS thread pool in every Python worker. FSF manages its
            # own explicitly configured search threads independently.
            env_keys=("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS")
            old_env={k:os.environ.get(k) for k in env_keys}
            os.environ.update({k:"1" for k in env_keys})
            pool=None
            def submit():
                nonlocal game
                game+=1
                future=pool.submit(teacher_game_task,worker_args,rng.getrandbits(64),f"{run}:{game}",min(a.max_plies,a.positions-len(rows)))
                pending[future]=game
            try:
                pool=ProcessPoolExecutor(max_workers=workers,mp_context=ctx,initializer=init_teacher_worker,initargs=(worker_args,stop))
                for _ in range(workers):submit()
                while pending and len(rows)<a.positions:
                    done,_=wait(pending,return_when=FIRST_COMPLETED)
                    for f in sorted(done,key=lambda x:pending[x]):
                        n=pending.pop(f);new,missing,reason,error=f.result()
                        if len(rows)>=a.positions:break
                        new=new[:a.positions-len(rows)];rows.extend(new)
                        record(n,len(new),missing,reason)
                        if error:raise RuntimeError(f"teacher worker game {n} failed:\n{error}")
                        if len(rows)<a.positions:submit()
            finally:
                stop.set()
                try:
                    if pool is not None:pool.shutdown(wait=True,cancel_futures=True)
                finally:
                    for k,v in old_env.items():
                        if v is None:os.environ.pop(k,None)
                        else:os.environ[k]=v
    finally:
        if len(rows)>last_saved:
            save_rows(out,rows);print(f"preserved {len(rows)} teacher rows in {out}",flush=True)
    print(f"saved {len(rows)} teacher rows to {out}",flush=True)

def validate_row(r):
    if r.get("format")!=1 or r.get("variant")!=VARIANT:raise ValueError("invalid dataset format")
    legal=r["legal"];policy=r["policy"];w=r["wdl"]
    if not legal or len(set(legal))!=len(legal) or any(not isinstance(i,int) or not 0<=i<ACTION_SIZE for i in legal):raise ValueError("invalid legal mask")
    if not policy or len({i for i,_ in policy})!=len(policy) or any(i not in legal or not math.isfinite(p) or p<0 for i,p in policy) or abs(sum(p for _,p in policy)-1)>1e-4:raise ValueError("invalid policy")
    if len(w)!=3 or any(not math.isfinite(p) or p<0 for p in w) or abs(sum(w)-1)>1e-4:raise ValueError("invalid WDL")
    weight=r.get("policy_weight",1.)
    if not isinstance(weight,(int,float)) or not math.isfinite(weight) or not 0<=weight<=1:raise ValueError("invalid policy weight")
    return r

def train(a):
    import torch
    from model import JanggiNet,load_model
    from torch.utils.data import DataLoader
    rows=[validate_row(r) for r in load_rows(a.data)]
    if a.teacher_fraction==0:rows=[r for r in rows if not teacher_target(r)]
    if not rows:raise ValueError("empty training set")
    rng=random.Random(a.seed);torch.manual_seed(a.seed)
    groups=sorted({r["game"] for r in rows});rng.shuffle(groups)
    if len(groups)<2:raise ValueError("need >=2 distinct games for held-out validation")
    valgroups=set(groups[:max(1,len(groups)//10)])
    tr=[r for r in rows if r["game"] not in valgroups];va=[r for r in rows if r["game"] in valgroups]
    if getattr(a,"strict_teacher_fraction",False):
        tr=strict_teacher_mix(tr,a.teacher_fraction,rng,getattr(a,"train_positions",0),getattr(a,"reanalysis_share",.55))
        va=strict_teacher_mix(va,a.teacher_fraction,rng,getattr(a,"validation_positions",0),getattr(a,"reanalysis_share",.55))
        print(json.dumps({"curriculum_mix":{"target_teacher_fraction":a.teacher_fraction,
              "train_rows":len(tr),"train_teacher":sum(map(teacher_target,tr)),
              "train_reanalysis":sum(r.get("target_source")=="fsf_reanalysis" for r in tr),
              "validation_rows":len(va),"validation_teacher":sum(map(teacher_target,va))}}),flush=True)
    elif a.teacher_fraction is not None:
        def mix(sample):
            teachers=[r for r in sample if teacher_target(r)]; own=[r for r in sample if not teacher_target(r)]
            if not own:return sample
            n=min(len(teachers),int(len(own)*a.teacher_fraction/(1-a.teacher_fraction)))
            fresh=[r for r in teachers if r.get("target_source")=="fsf_reanalysis"];old=[r for r in teachers if r.get("target_source")!="fsf_reanalysis"]
            m=min(n,len(fresh));return own+rng.sample(fresh,m)+rng.sample(old,n-m)
        tr,va=mix(tr),mix(va)
    if not tr or not va:raise ValueError("empty train/validation split")
    device=("cuda" if torch.cuda.is_available() else "cpu") if a.device=="auto" else a.device
    if a.resume and Path(a.resume).resolve()==Path(a.out).resolve():raise ValueError("candidate output must differ from Champion")
    if a.resume:net,state=load_model(a.resume,device);arch=state["arch"]
    else:arch=dict(channels=a.channels,blocks=a.blocks);net=JanggiNet(**arch).to(device)
    distill=getattr(a,"distill_weight",0.); legacy=getattr(a,"legacy_policy_weight",1.)
    anchor=None
    if distill:
        if not a.resume:raise ValueError("distillation needs --resume Champion")
        anchor,_=load_model(a.resume,device);anchor.eval();anchor.requires_grad_(False)
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=1e-4)
    amp=amp_enabled(device)
    scaler=torch.amp.GradScaler("cuda",enabled=amp)
    def collate(rs):
        x=np.stack([features(r["fen"],r["history"]) for r in rs]);legal=np.zeros((len(rs),ACTION_SIZE),bool)
        pi=np.zeros((len(rs),ACTION_SIZE),np.float32)
        for j,r in enumerate(rs):
            legal[j,r["legal"]]=True
            for i,p in r["policy"]:pi[j,i]=p
        return tuple(torch.from_numpy(z) for z in (x,legal,pi,np.asarray([r["wdl"] for r in rs],np.float32),np.asarray([policy_weight(r,legacy) for r in rs],np.float32),np.asarray([not teacher_target(r) for r in rs],np.float32)))
    trainloader=DataLoader(tr,batch_size=a.batch,shuffle=True,collate_fn=collate)
    validloader=DataLoader(va,batch_size=a.batch,shuffle=False,collate_fn=collate)
    def epoch(loader,training):
        net.train(training);stats=torch.zeros(5,device=device);count=0
        for x,legal,pi,wd,pw,own in loader:
            x,legal,pi,wd,pw,own=(z.to(device) for z in (x,legal,pi,wd,pw,own))
            if training:opt.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(training):
                with torch.autocast(device_type=device.split(":")[0],dtype=torch.float16,enabled=amp):
                    logits,v=net(x)
                masked=logits.float().masked_fill(~legal,-1e9)
                logp=masked.log_softmax(dim=1);logv=v.float().log_softmax(dim=1)
                per_p=-(pi*logp).sum(dim=1);p=(per_p*pw).sum()/pw.sum().clamp_min(1.)
                q=-(wd*logv).sum(dim=1).mean()
                loss=p+q;kd=torch.zeros((),device=device)
                if training and anchor is not None:
                    with torch.no_grad(),torch.autocast(device_type=device.split(":")[0],dtype=torch.float16,enabled=amp):
                        ref_p,ref_v=anchor(x)
                    rp=ref_p.float().masked_fill(~legal,-1e9).softmax(dim=1);rv=ref_v.float().softmax(dim=1)
                    # KL relative to frozen Champion; real teacher targets remain unregularized.
                    dp=(rp*(rp.clamp_min(1e-12).log()-logp)).sum(dim=1)
                    dv=(rv*(rv.clamp_min(1e-12).log()-logv)).sum(dim=1)
                    kd=((dp+dv)*own).mean()
                    loss=loss+distill*kd
                if training:
                    scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
                    scaler.step(opt);scaler.update()
            n=len(x);count+=n
            stats+=torch.stack(((per_p.detach()*pw).sum(),q.detach()*n,((masked.argmax(1)==pi.argmax(1)).float()*pw).sum(),kd.detach()*n,pw.sum()))
        pt,qt,at,dt,weight=stats.cpu().tolist()
        pp,qq,acc,dd=pt/max(weight,1e-12),qt/count,at/max(weight,1e-12),dt/count
        return dict(loss=pp+qq,policy=pp,wdl=qq,top1=acc,distill=dd)
    p=Path(a.out);p.parent.mkdir(parents=True,exist_ok=True);best=float("inf")
    print(f"device={device} precision={'fp16' if amp else 'fp32'} training={len(tr)} validation={len(va)} groups={len(groups)} distill={distill} teacher_train={sum(teacher_target(r) for r in tr)} effective_policy_train={sum(policy_weight(r,legacy) for r in tr):.1f}",flush=True)
    stale=0;best_epoch=None
    for ep in range(a.epochs):
        t=epoch(trainloader,True);v=epoch(validloader,False)
        print(json.dumps(dict(epoch=ep+1,train=t,validation=v)),flush=True)
        if math.isfinite(v["loss"]) and v["loss"]<best:
            best=v["loss"];best_epoch=ep+1;stale=0;tmp=p.with_name(p.name+".tmp")
            torch.save(dict(format=1,arch=arch,model=net.state_dict(),validation=v,epoch=ep+1),tmp);replace_with_retry(tmp,p)
        else:
            stale+=1
            if a.patience and stale>=a.patience:print("early stopping: validation did not improve",flush=True);break
    if best_epoch is None:raise RuntimeError("no finite validation loss; no new checkpoint saved")
    print(f"checkpoint saved: {p} best_epoch={best_epoch} best_validation_loss={best:.6f}",flush=True)

def selfplay(a):
    if a.visits<2:raise ValueError("self-play requires >=2 visits")
    if not a.model:raise ValueError("self-play requires trained checkpoint")
    rng=random.Random(a.seed); rows=[];run=uuid.uuid4().hex;complete=0;truncated=0
    deep=getattr(a,"deep_visits",0);fraction=getattr(a,"deep_fraction",0.);cheap_weight=getattr(a,"cheap_policy_weight",0.)
    formation_queue=[];formation_counts={}
    balanced=getattr(a,"balanced_openings",False)
    launched=0;active=[];steps=0;deep_rows=0;started=time.monotonic();last_log=started
    print(f"selfplay started games={a.games} parallel={a.parallel} visits={a.visits} device={a.device}",flush=True)
    with LiveViewer(getattr(a,"watch",False)) as viewer, Engine(a.engine,a.model,a.device) as engine:
        while launched<a.games or active:
            while launched<a.games and len(active)<a.parallel:
                launched+=1
                if balanced:
                    if not formation_queue:formation_queue=balanced_start_fens(rng)
                    fen=formation_queue.pop()
                else:fen=start_fen(rng)
                formation_counts[fen]=formation_counts.get(fen,0)+1
                active.append(dict(fen=fen,moves=[],rows=[],id=f"{run}:{launched}"))
            live=[];frames=[]
            for g in active:
                cur,legal,result=inspect(g["fen"],g["moves"])
                if viewer.process is not None:
                    frames.append(game_view(g,cur,"finished" if result is not None else "capped" if len(g["moves"])>=a.max_plies else "playing"))
                if result is not None:
                    # Result is relative to side to move after the whole sequence.
                    for ply,r in g["rows"]:
                        r["wdl"]=result_wdl(result if (len(g["moves"])-ply)%2==0 else -result)
                        rows.append(r)
                    complete+=1
                elif len(g["moves"])>=a.max_plies:truncated+=1
                else:g["cur"]=cur;g["legal"]=legal;live.append(g)
            active=live
            viewer.publish(frames,launched=launched,complete=complete,truncated=truncated,rows=len(rows),total=a.games,visits=a.visits)
            if not active:continue
            reports=[]
            for budget,group in search_groups(active,a.visits,deep,fraction,rng).items():
                batch=engine.search([dict(fen=g["fen"],moves=g["moves"]) for _,g in group],budget,True,rng.randrange(1<<63))
                reports.extend((i,g,r,budget) for (i,g),r in zip(group,batch))
            for _,g,report,budget in sorted(reports,key=lambda x:x[0]):
                policy=report["policy"]
                if set(x["move"] for x in policy)!=set(g["legal"]):raise RuntimeError("search/rules mismatch")
                visits=np.array([m["visits"] for m in policy],dtype=np.float64)
                if visits.sum()<=0:raise RuntimeError("no search visits")
                pi=visits/visits.sum()
                record=row(g["id"],g["cur"],g["moves"],g["legal"],[(m["move"],p) for m,p in zip(policy,pi) if p>0],None,"selfplay")
                record.update(start_fen=g["fen"],full_history=list(g["moves"]),search_visits=budget,search_value=float(report["value"]))
                if deep>a.visits and fraction>0:
                    record["policy_weight"]=1. if budget==deep else cheap_weight
                    deep_rows+=int(budget==deep)
                g["rows"].append((len(g["moves"]),record))
                m=rng.choices([m["move"] for m in policy],pi.tolist())[0] if len(g["moves"])<a.temperature_plies else report["bestmove"]
                g["moves"].append(m);steps+=1
            now=time.monotonic()
            if now-last_log>=5:
                elapsed=max(.001,now-started);pending=sum(len(g["rows"]) for g in active)
                print(f"selfplay launched={launched} complete={complete} truncated={truncated} rows={len(rows)} pending={pending} plies={steps} deep={deep_rows} speed={steps/elapsed:.1f} ply/s elapsed={elapsed:.0f}s",flush=True);last_log=now
    if not rows:raise RuntimeError("no completed self-play games; increase max plies")
    save_rows(a.out,rows)
    print(f"selfplay games={complete} truncated={truncated} rows={len(rows)} launched_formations={len(formation_counts)}/16",flush=True)

def paired_score(pairs,seed):
    x=np.asarray(pairs,dtype=np.float64).mean(axis=1)
    rng=np.random.default_rng(seed)
    samples=x[rng.integers(len(x),size=(2000,len(x)))].mean(axis=1)
    return float(x.mean()),float(np.quantile(samples,.05))

def arena_match(a):
    rng=random.Random(a.seed);pairs=[];counts=dict(win=0,draw=0,loss=0,capped=0)
    started=time.monotonic();decision=None
    parallel=getattr(a,"arena_parallel",16);sequential=getattr(a,"sequential",False)
    # FSF opponent remains sequential, preserving its search-state semantics.
    openings=paired_openings(a,rng,start_fen,random_opening)
    def serial(candidate,opponent):
        for fen,opening in openings:
            scores=[];capped=0
            for color in (0,1):
                moves=list(opening);opponent.newgame()
                while True:
                    cur,legal,end=inspect(fen,moves)
                    if end is not None:
                        val=end if len(moves)%2==color else -end
                        score=(val+1)/2;break
                    if len(moves)>=a.max_plies:score=.5;capped+=1;break
                    if len(moves)%2==color:m=candidate.search([dict(fen=fen,moves=moves)],a.visits)[0]["bestmove"]
                    else:m,_=opponent.analyse(fen,moves,a.nodes)
                    if m not in legal:raise RuntimeError(f"illegal arena move {m}")
                    moves.append(m)
                scores.append(score)
            yield scores,capped
    print(f"arena started pairs={a.pairs} parallel_games={parallel if a.opponent else 1} sequential={sequential}",flush=True)
    with Engine(a.engine,a.model,a.device) as candidate:
        opponent=Engine(a.engine,a.opponent,a.device) if a.opponent else Teacher(a.fsf,a.threads,1,a.hash_mb,a.evalfile)
        with opponent:
            games=batched_pairs(a,openings,candidate,opponent,inspect) if a.opponent else serial(candidate,opponent)
            try:
                for scores,capped in games:
                    counts["capped"]+=capped
                    for score in scores:counts["win" if score==1 else "draw" if score==.5 else "loss"]+=1
                    pairs.append(scores)
                    win_e,loss_e=evidence(pairs) if sequential else (None,None)
                    suffix=f" e_win={win_e:.3f} e_loss={loss_e:.3f}" if sequential else ""
                    print(f"pair {len(pairs)}/{a.pairs}: {scores} {counts}{suffix}",flush=True)
                    if sequential:
                        decision=sequential_decision(pairs,counts["capped"],a.min_pairs,a.alpha)
                        if decision:break
            finally:
                games.close()
    score,lower=paired_score(pairs,a.seed)
    fixed_pass=bool(len(pairs)>=20 and lower>.5 and counts["capped"]==0)
    if sequential:
        # No fixed-sample fallback after repeated looks: require evidence
        # threshold for promotion, plus the original gate safeguards.
        promote=bool(decision=="early_promote" and fixed_pass)
        decision=("promote" if promote else "reject" if decision=="early_reject" else "inconclusive")
        win_e,loss_e=evidence(pairs)
    else:
        promote=fixed_pass;decision="promote" if promote else "not_promoted";win_e=loss_e=None
    if getattr(a,"screen_only",False):promote=False;decision="screen_only"
    report=dict(**counts,pairs=len(pairs),requested_pairs=a.pairs,score=score,paired_lower_95=lower,promote=promote,
                decision=decision,early_stopped=len(pairs)<a.pairs,elapsed_seconds=round(time.monotonic()-started,3),
                sequential=sequential,e_win=win_e,e_loss=loss_e,alpha=a.alpha if sequential else None,
                budget=dict(visits=a.visits,opponent_visits=(a.opponent_visits or a.visits) if a.opponent else None,fsf_nodes=None if a.opponent else a.nodes,parallel_games=parallel if a.opponent else 1),
                model=str(a.model),opponent=str(a.opponent or a.fsf),pair_scores=pairs)
    if a.out:
        p=Path(a.out);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+".tmp")
        tmp.write_text(json.dumps(report,indent=2));replace_with_retry(tmp,p)
    print(json.dumps(report),flush=True);return report

def arena(a):
    """Optional cheap screen; only an independent full gate can promote."""
    screen_pairs=getattr(a,"screen_pairs",0)
    if screen_pairs==0:return arena_match(a)
    started=time.monotonic()
    # Never mix preliminary results with the full gate's statistics or seed.
    screen_args=argparse.Namespace(**vars(a))
    screen_args.pairs=screen_pairs;screen_args.visits=a.screen_visits
    screen_args.opponent_visits=a.screen_visits;screen_args.sequential=False;screen_args.screen_only=True
    screen_args.seed=a.seed ^ 0x5A17C0DE;screen_args.out=None
    print(f"SCREEN: {screen_pairs*2} games at {a.screen_visits} visits, threshold={a.screen_min_score:.1%}",flush=True)
    screen=arena_match(screen_args)
    screen["promote"]=False
    screen["decision"]="screen_pass" if screen["score"]>=a.screen_min_score and screen["capped"]==0 else "screen_reject"
    passed=screen["decision"]=="screen_pass"
    if passed:
        print("SCREEN passed; starting independent full-budget gate",flush=True)
        final_args=argparse.Namespace(**vars(a));final_args.out=None
        report=arena_match(final_args)
        report["screen"]=screen;report["screen_passed"]=True
    else:
        print("SCREEN rejected; skipping expensive full gate (not proof of regression)",flush=True)
        report=dict(screen)
        report.update(promote=False,decision="screen_reject",screen=screen,screen_passed=False,
                      requested_pairs=a.pairs,full_gate_run=False)
    report["full_gate_run"]=passed
    report["total_elapsed_seconds"]=round(time.monotonic()-started,3)
    if a.out:
        p=Path(a.out);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+".tmp")
        tmp.write_text(json.dumps(report,indent=2));replace_with_retry(tmp,p)
    print(json.dumps(report),flush=True);return report

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="command",required=True)
    def base(q):q.add_argument("--seed",type=int,default=42)
    def fsf(q):
        q.add_argument("--fsf");q.add_argument("--threads",type=int,default=1);q.add_argument("--hash-mb",type=int,default=64);q.add_argument("--evalfile");q.add_argument("--nodes",type=int,default=2000)
    def engine(q):
        q.add_argument("--engine",required=True);q.add_argument("--model",required=True);q.add_argument("--device",default="auto");q.add_argument("--visits",type=int,default=128);q.add_argument("--max-plies",type=int,default=320)
    q=sub.add_parser("teacher");base(q);fsf(q);q.add_argument("--positions",type=int,default=20000);q.add_argument("--multipv",type=int,default=8);q.add_argument("--max-plies",type=int,default=200);q.add_argument("--temperature",type=float,default=100.);q.add_argument("--out",required=True);q.add_argument("--workers",type=int,default=0,help="parallel FSF games; 0 = automatic logical CPU budget");q.add_argument("--resume-data",action="store_true",help="continue from an existing teacher JSONL to the total --positions target");q.add_argument("--max-empty-games",type=int,default=12);q.set_defaults(func=teacher_data)
    q=sub.add_parser("train");base(q);q.add_argument("--data",nargs="+",required=True);q.add_argument("--out",required=True);q.add_argument("--resume");q.add_argument("--channels",type=int,default=96);q.add_argument("--blocks",type=int,default=6);q.add_argument("--epochs",type=int,default=3);q.add_argument("--batch",type=int,default=128);q.add_argument("--lr",type=float,default=.001);q.add_argument("--device",default="auto");q.add_argument("--teacher-fraction",type=float);q.add_argument("--strict-teacher-fraction",action="store_true");q.add_argument("--train-positions",type=int,default=0);q.add_argument("--validation-positions",type=int,default=0);q.add_argument("--reanalysis-share",type=float,default=.55);q.add_argument("--distill-weight",type=float,default=0.);q.add_argument("--legacy-policy-weight",type=float,default=1.);q.add_argument("--patience",type=int,default=1);q.set_defaults(func=train)
    q=sub.add_parser("selfplay");base(q);engine(q);q.add_argument("--games",type=int,default=64);q.add_argument("--parallel",type=int,default=16);q.add_argument("--temperature-plies",type=int,default=24);q.add_argument("--balanced-openings",action="store_true",help="cycle through all 16 initial formations before repeating");q.add_argument("--out",required=True);q.add_argument("--watch",action=argparse.BooleanOptionalAction,default=default_watch(),help="live Tkinter spectator (default on desktop; --no-watch for headless)");q.add_argument("--deep-visits",type=int,default=0);q.add_argument("--deep-fraction",type=float,default=0.);q.add_argument("--cheap-policy-weight",type=float,default=0.);q.set_defaults(func=selfplay)
    q=sub.add_parser("arena");base(q);engine(q);fsf(q);q.add_argument("--opponent");q.add_argument("--opponent-visits",type=int);q.add_argument("--pairs",type=int,default=20);q.add_argument("--opening-plies",type=int,default=4);q.add_argument("--out");q.add_argument("--arena-parallel",type=int,default=16,help="concurrent games for neural gates, even, 2-512");q.add_argument("--sequential",action="store_true",help="optional anytime-valid paired evidence stopping");q.add_argument("--min-pairs",type=int,default=12);q.add_argument("--alpha",type=float,default=.05);q.add_argument("--screen-pairs",type=int,default=0,help="optional cheap preliminary paired games; 0 disables");q.add_argument("--screen-visits",type=int,default=8);q.add_argument("--screen-min-score",type=float,default=.55);q.set_defaults(func=arena)
    q=sub.add_parser("reanalyse");base(q);fsf(q);q.add_argument("--data",nargs="+",required=True);q.add_argument("--out",required=True);q.add_argument("--positions",type=int,default=512);q.add_argument("--workers",type=int,default=4);q.add_argument("--multipv",type=int,default=8);q.add_argument("--temperature",type=float,default=100.);q.add_argument("--value-mix",type=float,default=.5);q.set_defaults(func=lambda a:reanalyse(a,validate_row,inspect,Teacher))
    a=p.parse_args()
    for k in ("seed","positions","nodes","threads","hash_mb","multipv","max_empty_games","max_plies","temperature","channels","blocks","epochs","batch","lr","visits","games","parallel","pairs"):
        if hasattr(a,k) and getattr(a,k)<=0 and k!="seed":p.error(f"--{k.replace('_','-')} must be positive")
    if getattr(a,"teacher_fraction",None) is not None and not 0<=a.teacher_fraction<1:p.error("teacher fraction must be in [0,1)")
    if a.command=="teacher" and not a.fsf:p.error("--fsf required")
    if a.command=="teacher" and a.workers<0:p.error("--workers must be >= 0 (0 = auto)")
    if a.command=="arena" and bool(a.fsf)==bool(a.opponent):p.error("choose exactly one of --fsf and --opponent")
    if a.command=="arena" and (not 2<=a.arena_parallel<=512 or a.arena_parallel%2):p.error("--arena-parallel must be even and in [2,512]")
    if a.command=="arena" and (a.screen_pairs<0 or a.screen_visits<2 or not 0<=a.screen_min_score<=1 or (a.screen_pairs and (not a.opponent or a.screen_visits>a.visits))):p.error("screen requires neural opponent, nonnegative pairs, visits in [2,full visits], score in [0,1]")
    if a.command=="arena" and a.sequential and (not a.opponent or not 0<a.alpha<1 or not 1<=a.min_pairs<=a.pairs or (a.opponent_visits is not None and a.opponent_visits!=a.visits)):p.error("sequential gate needs a neural opponent, equal visits, valid alpha/min-pairs")
    if a.command=="selfplay" and not 1<=a.parallel<=512:p.error("parallel must be in [1,512]")
    for k in ("distill_weight","legacy_policy_weight","cheap_policy_weight","deep_fraction","value_mix"):
        if hasattr(a,k) and not 0<=getattr(a,k)<=1:p.error(f"--{k.replace('_','-')} must be in [0,1]")
    if a.command=="train" and a.patience<0:p.error("--patience must be nonnegative")
    if a.command=="train" and (a.train_positions<0 or a.validation_positions<0 or not 0<=a.reanalysis_share<=1 or (a.strict_teacher_fraction and a.teacher_fraction is None) or ((a.train_positions or a.validation_positions) and not a.strict_teacher_fraction)):p.error("strict mixture needs teacher fraction, nonnegative position limits and valid reanalysis share")
    if a.command=="selfplay" and a.deep_fraction and a.deep_visits<=a.visits:p.error("--deep-visits must exceed --visits")
    if a.command=="reanalyse" and (not a.fsf or a.workers<1):p.error("reanalyse requires FSF and positive workers")
    a.func(a)
if __name__=="__main__":main()
