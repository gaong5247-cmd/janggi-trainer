# SPDX-License-Identifier: GPL-3.0-or-later
"""Teacher -> supervised checkpoint -> paired arena -> independent self-play."""
import argparse,json,random,math,os,hashlib,shutil,uuid
from pathlib import Path
import numpy as np
from common import *
from rules import inspect,random_opening
from clients import Teacher,Engine

def row(game,current,moves,legal,policy,target,source):
    return dict(format=1,variant=VARIANT,game=game,fen=current,history=list(moves[-4:]),
                legal=[index(m) for m in legal],policy=[[index(m),float(p)] for m,p in policy],
                wdl=target,source=source)

def teacher_data(a):
    # Teacher labels are valid independently of the final game result. Checkpoint
    # at game boundaries so a terminal opening or interrupted search cannot lose
    # previous games. Atomic replacement keeps the previous snapshot readable.
    out=Path(a.out)
    resume=getattr(a,"resume_data",False)
    rows=[]
    if resume and out.exists():
        rows=[validate_row(r) for r in load_rows([out])]
        if any(r["source"]!="fsf" for r in rows):
            raise ValueError("resume-data requires an FSF teacher dataset")
        if len(rows)>a.positions:
            raise ValueError("existing dataset exceeds requested position count")
        print(f"resuming {len(rows)}/{a.positions} teacher rows",flush=True)
    if len(rows)==a.positions:
        print(f"teacher target already reached: {out}",flush=True);return
    rng=random.Random(a.seed+len(rows));game_no=0;run=uuid.uuid4().hex
    empty_streak=0;last_saved=len(rows)
    max_empty=getattr(a,"max_empty_games",12)
    try:
        with Teacher(a.fsf,a.threads,a.multipv,a.hash_mb,a.evalfile) as fsf:
            while len(rows)<a.positions:
                game_no+=1;fsf.newgame()
                fen=start_fen(rng);moves=random_opening(fen,rng,rng.randrange(0,7))
                before=len(rows);missing=0;reason="ply limit"
                for _ in range(a.max_plies):
                    current,legal,end=inspect(fen,moves)
                    if end is not None:reason="terminal position";break
                    best,pvs=fsf.analyse(fen,moves,a.nodes)
                    if best not in legal:
                        raise RuntimeError(f"FSF/pyffish rules mismatch: {best} not in {legal}")
                    bymove={p["move"]:p for p in pvs if p["move"] in legal}
                    if best not in bymove:
                        # Low node budget + MultiPV can end before an exact PV.
                        # Retry the same position once at higher budget, single PV.
                        retry_best,retry_pvs=fsf.analyse_single(fen,moves,max(2000,a.nodes*4))
                        if retry_best not in legal:
                            raise RuntimeError(f"FSF/pyffish rules mismatch on retry: {retry_best} not in {legal}")
                        retry_map={p["move"]:p for p in retry_pvs if p["move"] in legal}
                        if retry_best in retry_map:
                            best,bymove=retry_best,retry_map
                        else:
                            missing+=1;moves.append(best);continue
                    def quality(p):
                        return p["score"] if p["kind"]=="cp" else (1 if p["score"]>0 else -1)*(10000-min(1000,abs(p["score"])))
                    candidates=list(bymove.values())
                    probs=stable_softmax([quality(p) for p in candidates],a.temperature)
                    score=bymove[best]
                    rows.append(row(f"{run}:{game_no}",current,moves,legal,[(p["move"],q) for p,q in zip(candidates,probs)],wdl(score["score"],score["kind"]=="mate"),"fsf"))
                    if len(rows)>=a.positions:break
                    moves.append(rng.choices([p["move"] for p in candidates],probs)[0] if rng.random()<.20 else best)
                if len(rows)==before:
                    empty_streak+=1
                    print(f"teacher game={game_no} skipped (no exact PV; {reason}; missing={missing}; consecutive={empty_streak}/{max_empty}) positions={len(rows)}/{a.positions}",flush=True)
                    if empty_streak>=max_empty:
                        raise RuntimeError("too many consecutive empty teacher games; check FSF compatibility, node budget and MultiPV")
                    continue
                empty_streak=0
                save_rows(out,rows);last_saved=len(rows)
                print(f"teacher game={game_no} positions={len(rows)}/{a.positions} (+{len(rows)-before}, checkpoint saved, missing={missing})",flush=True)
    finally:
        # A failing search or Ctrl+C can happen midway through a good game.
        if len(rows)>last_saved:
            save_rows(out,rows)
            print(f"preserved {len(rows)} teacher rows in {out}",flush=True)
    print(f"saved {len(rows)} teacher rows to {out}",flush=True)

def validate_row(r):
    if r.get("format")!=1 or r.get("variant")!=VARIANT:raise ValueError("invalid dataset format")
    legal=r["legal"];policy=r["policy"];w=r["wdl"]
    if not legal or len(set(legal))!=len(legal) or any(not isinstance(i,int) or not 0<=i<ACTION_SIZE for i in legal):raise ValueError("invalid legal mask")
    if not policy or len({i for i,_ in policy})!=len(policy) or any(i not in legal or not math.isfinite(p) or p<0 for i,p in policy) or abs(sum(p for _,p in policy)-1)>1e-4:raise ValueError("invalid policy")
    if len(w)!=3 or any(not math.isfinite(p) or p<0 for p in w) or abs(sum(w)-1)>1e-4:raise ValueError("invalid WDL")
    return r

def train(a):
    import torch
    from model import JanggiNet,load_model
    from torch.utils.data import DataLoader
    rows=[validate_row(r) for r in load_rows(a.data)]
    if a.teacher_fraction==0:rows=[r for r in rows if r["source"]!="fsf"]
    if not rows:raise ValueError("empty training set")
    rng=random.Random(a.seed);torch.manual_seed(a.seed)
    groups=sorted({r["game"] for r in rows});rng.shuffle(groups)
    if len(groups)<2:raise ValueError("need >=2 distinct games for held-out validation")
    valgroups=set(groups[:max(1,len(groups)//10)])
    tr=[r for r in rows if r["game"] not in valgroups];va=[r for r in rows if r["game"] in valgroups]
    if a.teacher_fraction is not None:
        def mix(sample):
            teachers=[r for r in sample if r["source"]=="fsf"]; own=[r for r in sample if r["source"]!="fsf"]
            if not own:return sample
            n=min(len(teachers),int(len(own)*a.teacher_fraction/(1-a.teacher_fraction)))
            return own+rng.sample(teachers,n)
        tr,va=mix(tr),mix(va)
    device=("cuda" if torch.cuda.is_available() else "cpu") if a.device=="auto" else a.device
    if a.resume:net,state=load_model(a.resume,device);arch=state["arch"]
    else:arch=dict(channels=a.channels,blocks=a.blocks);net=JanggiNet(**arch).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=1e-4)
    scaler=torch.amp.GradScaler("cuda",enabled=device.startswith("cuda"))
    def collate(rs):
        x=np.stack([features(r["fen"],r["history"]) for r in rs]);legal=np.zeros((len(rs),ACTION_SIZE),bool)
        pi=np.zeros((len(rs),ACTION_SIZE),np.float32)
        for j,r in enumerate(rs):
            legal[j,r["legal"]]=True
            for i,p in r["policy"]:pi[j,i]=p
        return tuple(torch.from_numpy(z) for z in (x,legal,pi,np.asarray([r["wdl"] for r in rs],np.float32)))
    trainloader=DataLoader(tr,batch_size=a.batch,shuffle=True,collate_fn=collate)
    validloader=DataLoader(va,batch_size=a.batch,shuffle=False,collate_fn=collate)
    def epoch(loader,training):
        net.train(training);stats=np.zeros(4);count=0
        for x,legal,pi,wd in loader:
            x,legal,pi,wd=(z.to(device) for z in (x,legal,pi,wd))
            if training:opt.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(training):
                with torch.autocast(device_type=device.split(":")[0],dtype=torch.float16,enabled=device.startswith("cuda")):
                    logits,v=net(x)
                masked=logits.float().masked_fill(~legal,-1e9)
                p=-(pi*masked.log_softmax(dim=1)).sum(dim=1).mean()
                q=-(wd*v.float().log_softmax(dim=1)).sum(dim=1).mean()
                loss=p+q
                if training:
                    scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
                    scaler.step(opt);scaler.update()
            n=len(x);count+=n
            stats+=n*np.array([loss.item(),p.item(),q.item(),(masked.argmax(1)==pi.argmax(1)).float().mean().item()])
        return dict(zip(("loss","policy","wdl","top1"),(stats/count).tolist()))
    p=Path(a.out);p.parent.mkdir(parents=True,exist_ok=True);best=float("inf")
    print(f"device={device} training={len(tr)} validation={len(va)} groups={len(groups)}",flush=True)
    for ep in range(a.epochs):
        t=epoch(trainloader,True);v=epoch(validloader,False)
        print(json.dumps(dict(epoch=ep+1,train=t,validation=v)),flush=True)
        if v["loss"]<best:
            best=v["loss"];tmp=p.with_name(p.name+".tmp")
            torch.save(dict(format=1,arch=arch,model=net.state_dict(),validation=v,epoch=ep+1),tmp);os.replace(tmp,p)
    print(f"checkpoint saved: {p}",flush=True)

def selfplay(a):
    if a.visits<2:raise ValueError("self-play requires >=2 visits")
    if not a.model:raise ValueError("self-play requires trained checkpoint")
    rng=random.Random(a.seed); rows=[];run=uuid.uuid4().hex;complete=0;truncated=0
    launched=0;active=[]
    with Engine(a.engine,a.model,a.device) as engine:
        while launched<a.games or active:
            while launched<a.games and len(active)<a.parallel:
                launched+=1
                active.append(dict(fen=start_fen(rng),moves=[],rows=[],id=f"{run}:{launched}"))
            live=[]
            for g in active:
                cur,legal,result=inspect(g["fen"],g["moves"])
                if result is not None:
                    # Result is relative to side to move after the whole sequence.
                    for ply,r in g["rows"]:
                        r["wdl"]=result_wdl(result if (len(g["moves"])-ply)%2==0 else -result)
                        rows.append(r)
                    complete+=1
                elif len(g["moves"])>=a.max_plies:truncated+=1
                else:g["cur"]=cur;g["legal"]=legal;live.append(g)
            active=live
            if not active:continue
            reports=engine.search([dict(fen=g["fen"],moves=g["moves"]) for g in active],a.visits,True,rng.randrange(1<<63))
            for g,report in zip(active,reports):
                policy=report["policy"]
                if set(x["move"] for x in policy)!=set(g["legal"]):raise RuntimeError("search/rules mismatch")
                visits=np.array([m["visits"] for m in policy],dtype=np.float64)
                if visits.sum()<=0:raise RuntimeError("no search visits")
                pi=visits/visits.sum()
                g["rows"].append((len(g["moves"]),row(g["id"],g["cur"],g["moves"],g["legal"],[(m["move"],p) for m,p in zip(policy,pi) if p>0],None,"selfplay")))
                m=rng.choices([m["move"] for m in policy],pi.tolist())[0] if len(g["moves"])<a.temperature_plies else report["bestmove"]
                g["moves"].append(m)
            if active and len(active[0]["moves"])%10==0:print(f"selfplay launched={launched} complete={complete} truncated={truncated} rows={len(rows)}",flush=True)
    if not rows:raise RuntimeError("no completed self-play games; increase max plies")
    save_rows(a.out,rows)
    print(f"selfplay games={complete} truncated={truncated} rows={len(rows)}",flush=True)

def paired_score(pairs,seed):
    x=np.asarray(pairs,dtype=np.float64).mean(axis=1)
    rng=np.random.default_rng(seed)
    samples=x[rng.integers(len(x),size=(2000,len(x)))].mean(axis=1)
    return float(x.mean()),float(np.quantile(samples,.05))

def arena(a):
    rng=random.Random(a.seed);pairs=[];counts=dict(win=0,draw=0,loss=0,capped=0)
    with Engine(a.engine,a.model,a.device) as candidate:
        opponent=Engine(a.engine,a.opponent,a.device) if a.opponent else Teacher(a.fsf,a.threads,1,a.hash_mb,a.evalfile)
        with opponent:
            for pair in range(a.pairs):
                fen=start_fen(rng);opening=random_opening(fen,rng,a.opening_plies);scores=[]
                for color in (0,1):
                    moves=list(opening)
                    if isinstance(opponent,Teacher):opponent.newgame()
                    while True:
                        cur,legal,end=inspect(fen,moves)
                        if end is not None:
                            val=end if len(moves)%2==color else -end
                            score=(val+1)/2;break
                        if len(moves)>=a.max_plies:score=.5;counts["capped"]+=1;break
                        if len(moves)%2==color:m=candidate.search([dict(fen=fen,moves=moves)],a.visits)[0]["bestmove"]
                        elif isinstance(opponent,Teacher):m,_=opponent.analyse(fen,moves,a.nodes)
                        else:m=opponent.search([dict(fen=fen,moves=moves)],a.opponent_visits or a.visits)[0]["bestmove"]
                        if m not in legal:raise RuntimeError(f"illegal arena move {m}")
                        moves.append(m)
                    scores.append(score);counts["win" if score==1 else "draw" if score==.5 else "loss"]+=1
                pairs.append(scores);print(f"pair {pair+1}/{a.pairs}: {scores} {counts}",flush=True)
    score,lower=paired_score(pairs,a.seed)
    # Paired bootstrap is an exploratory gate, not a formal Elo/SPRT proof.
    promote=bool(a.pairs>=20 and lower>.5 and counts["capped"]==0)
    report=dict(**counts,pairs=a.pairs,score=score,paired_lower_95=lower,promote=promote,
                budget=dict(visits=a.visits,opponent_visits=(a.opponent_visits or a.visits) if a.opponent else None,fsf_nodes=None if a.opponent else a.nodes),
                model=str(a.model),opponent=str(a.opponent or a.fsf),pair_scores=pairs)
    if a.out:
        p=Path(a.out);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True);return report

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="command",required=True)
    def base(q):q.add_argument("--seed",type=int,default=42)
    def fsf(q):
        q.add_argument("--fsf");q.add_argument("--threads",type=int,default=1);q.add_argument("--hash-mb",type=int,default=64);q.add_argument("--evalfile");q.add_argument("--nodes",type=int,default=2000)
    def engine(q):
        q.add_argument("--engine",required=True);q.add_argument("--model",required=True);q.add_argument("--device",default="auto");q.add_argument("--visits",type=int,default=128);q.add_argument("--max-plies",type=int,default=320)
    q=sub.add_parser("teacher");base(q);fsf(q);q.add_argument("--positions",type=int,default=20000);q.add_argument("--multipv",type=int,default=8);q.add_argument("--max-plies",type=int,default=200);q.add_argument("--temperature",type=float,default=100.);q.add_argument("--out",required=True);q.add_argument("--resume-data",action="store_true",help="continue from an existing teacher JSONL to the total --positions target");q.add_argument("--max-empty-games",type=int,default=12);q.set_defaults(func=teacher_data)
    q=sub.add_parser("train");base(q);q.add_argument("--data",nargs="+",required=True);q.add_argument("--out",required=True);q.add_argument("--resume");q.add_argument("--channels",type=int,default=96);q.add_argument("--blocks",type=int,default=6);q.add_argument("--epochs",type=int,default=3);q.add_argument("--batch",type=int,default=128);q.add_argument("--lr",type=float,default=.001);q.add_argument("--device",default="auto");q.add_argument("--teacher-fraction",type=float);q.set_defaults(func=train)
    q=sub.add_parser("selfplay");base(q);engine(q);q.add_argument("--games",type=int,default=64);q.add_argument("--parallel",type=int,default=16);q.add_argument("--temperature-plies",type=int,default=24);q.add_argument("--out",required=True);q.set_defaults(func=selfplay)
    q=sub.add_parser("arena");base(q);engine(q);fsf(q);q.add_argument("--opponent");q.add_argument("--opponent-visits",type=int);q.add_argument("--pairs",type=int,default=20);q.add_argument("--opening-plies",type=int,default=4);q.add_argument("--out");q.set_defaults(func=arena)
    a=p.parse_args()
    for k in ("seed","positions","nodes","threads","hash_mb","multipv","max_empty_games","max_plies","temperature","channels","blocks","epochs","batch","lr","visits","games","parallel","pairs"):
        if hasattr(a,k) and getattr(a,k)<=0 and k!="seed":p.error(f"--{k.replace('_','-')} must be positive")
    if getattr(a,"teacher_fraction",None) is not None and not 0<=a.teacher_fraction<1:p.error("teacher fraction must be in [0,1)")
    if a.command=="teacher" and not a.fsf:p.error("--fsf required")
    if a.command=="arena" and bool(a.fsf)==bool(a.opponent):p.error("choose exactly one of --fsf and --opponent")
    if a.command=="selfplay" and not 1<=a.parallel<=512:p.error("parallel must be in [1,512]")
    a.func(a)
if __name__=="__main__":main()
