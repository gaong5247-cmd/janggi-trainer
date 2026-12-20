# SPDX-License-Identifier: GPL-3.0-or-later
"""Resumable adaptive FSF-to-self-play curriculum, independent of expert_next."""
import argparse,hashlib,json,math,os,shutil,subprocess,sys,uuid
from pathlib import Path
from common import replace_with_retry
from curriculum_policy import advance,validated_promotion
from windows_launcher import path,read_settings

ROOT=Path(__file__).resolve().parent

def atomic_json(p,obj):
    tmp=p.with_name(p.name+".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf-8")
    replace_with_retry(tmp,p)

def atomic_copy(src,dst):
    tmp=dst.with_name(dst.name+".tmp")
    shutil.copyfile(src,tmp)
    replace_with_retry(tmp,dst)

def signature(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()

def workers_auto():
    n=getattr(os,"process_cpu_count",os.cpu_count)() or 1
    if hasattr(os,"sched_getaffinity"):n=min(n,len(os.sched_getaffinity(0)))
    return max(1,n)

def parser():
    c=read_settings()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",required=True)
    p.add_argument("--resume",action="store_true",help="resume using saved configuration; optionally extend --generations")
    p.add_argument("--champion",help="starting checkpoint; never edited")
    p.add_argument("--teacher-data",nargs="+",default=[])
    p.add_argument("--replay",nargs="*",default=[],help="distinct older self-play/reanalysed data; not both copies of a game")
    p.add_argument("--engine",default=str(path(c["engine"])))
    p.add_argument("--fsf",default=str(path(c["fsf"])))
    p.add_argument("--evalfile",default=c["evalfile"] or None)
    p.add_argument("--device",default=c["device"])
    p.add_argument("--generations",type=int,default=100)
    p.add_argument("--target-gen",type=int,default=100)
    p.add_argument("--start-teacher",type=float,default=.85)
    p.add_argument("--min-teacher",type=float,default=0.)
    p.add_argument("--max-teacher",type=float,default=.90)
    p.add_argument("--max-drop",type=float,default=.02)
    p.add_argument("--stall-patience",type=int,default=3)
    p.add_argument("--recovery-step",type=float,default=.03)
    p.add_argument("--games",type=int,default=64)
    p.add_argument("--parallel",type=int,default=32)
    p.add_argument("--visits",type=int,default=16)
    p.add_argument("--independent-visits",type=int,default=32)
    p.add_argument("--deep-visits",type=int,default=64)
    p.add_argument("--deep-fraction",type=float,default=.15)
    p.add_argument("--max-plies",type=int,default=320)
    p.add_argument("--reanalysis-positions",type=int,default=4096)
    p.add_argument("--reanalysis-share",type=float,default=.55)
    p.add_argument("--nodes",type=int,default=2000)
    p.add_argument("--workers",type=int,default=0)
    p.add_argument("--replay-window",type=int,default=8)
    p.add_argument("--train-positions",type=int,default=18007)
    p.add_argument("--validation-positions",type=int,default=2000)
    p.add_argument("--lr",type=float,default=.0001)
    p.add_argument("--epochs",type=int,default=4)
    p.add_argument("--batch",type=int,default=128)
    p.add_argument("--distill-weight",type=float,default=.2)
    p.add_argument("--gate-visits",type=int,default=16)
    p.add_argument("--pairs",type=int,default=24)
    p.add_argument("--arena-parallel",type=int,default=32)
    p.add_argument("--screen-pairs",type=int,default=6)
    p.add_argument("--screen-visits",type=int,default=8)
    p.add_argument("--screen-min-score",type=float,default=.50)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--watch",action="store_true")
    return p

def validate(p,a):
    positive=("generations","target_gen","stall_patience","games","parallel","visits","independent_visits",
              "deep_visits","max_plies","nodes","replay_window","train_positions","validation_positions",
              "epochs","batch","gate_visits","pairs","arena_parallel","screen_visits")
    if any(getattr(a,k)<=0 for k in positive):p.error("positive budgets required")
    if not 0<=a.min_teacher<=a.start_teacher<=a.max_teacher<1 or a.start_teacher<=0:
        p.error("require 0 <= min-teacher <= start-teacher <= max-teacher < 1")
    if not 0<a.max_drop<=1 or not 0<a.recovery_step<=1 or not math.isfinite(a.lr) or a.lr<=0:
        p.error("invalid adaptation or learning rate")
    if any(not 0<=getattr(a,k)<=1 for k in ("deep_fraction","reanalysis_share","distill_weight","screen_min_score")):
        p.error("fractions must be in [0,1]")
    if not 2<=a.visits<=a.independent_visits or (a.deep_fraction and a.deep_visits<=a.independent_visits):
        p.error("invalid search budgets")
    if not 1<=a.parallel<=512 or a.workers<0 or a.reanalysis_positions<0:
        p.error("invalid worker budgets")
    if not 2<=a.arena_parallel<=512 or a.arena_parallel%2 or a.pairs<20 or a.gate_visits<2:
        p.error("full gate requires at least 20 pairs and valid parallelism")
    if a.screen_pairs<0 or not 2<=a.screen_visits<=a.gate_visits:
        p.error("invalid screen budget")

def run_generation(a,run,state,call):
    g=state["generation"]+1;folder=run/f"gen_{g:03}";folder.mkdir(exist_ok=True)
    ratio=state["teacher_ratio"];champion=run/state["champion"]
    progress=1-ratio/a.start_teacher
    visits=round(a.visits+(a.independent_visits-a.visits)*max(0,min(1,progress)))
    cheap_weight=.25+.75*max(0,min(1,progress))
    budget=round(a.reanalysis_positions*ratio/a.start_teacher) if ratio else 0
    plan=dict(generation=g,teacher_fraction=ratio,champion=str(champion),visits=visits,
              cheap_policy_weight=cheap_weight,reanalysis_positions=budget,
              seed=a.seed+g)
    plan_file=folder/"plan.json"
    if plan_file.exists() and json.loads(plan_file.read_text())!=plan:
        raise RuntimeError("generation plan differs from saved state")
    if not plan_file.exists():atomic_json(plan_file,plan)
    print(f"GEN {g:03}/{a.generations}: teacher={ratio:.2%} selfplay={1-ratio:.2%} visits={visits} reanalysis={budget}",flush=True)

    def stage(name,*args):
        out=folder/name
        if out.is_file() and out.stat().st_size:
            print(f"REUSE {out}",flush=True);return out
        if out.exists():raise RuntimeError(f"unexpected empty output: {out}")
        # Only publish a stage after a successful exit. Interrupted temporary
        # checkpoints/JSONL are retained, never mistaken for completed data.
        staged=folder/(name+".pending-"+uuid.uuid4().hex)
        call(*args,"--out",staged)
        if not staged.is_file() or not staged.stat().st_size:
            raise RuntimeError(f"stage produced no output: {staged}")
        replace_with_retry(staged,out)
        return out

    base=["--engine",a.engine,"--device",a.device]
    raw=stage("selfplay.jsonl","selfplay",*base,"--model",champion,
              "--games",a.games,"--parallel",a.parallel,"--visits",visits,
              "--max-plies",a.max_plies,"--deep-visits",a.deep_visits,
              "--deep-fraction",a.deep_fraction,"--cheap-policy-weight",cheap_weight,
              "--balanced-openings","--temperature-plies",40,"--seed",a.seed+g,
              "--watch" if a.watch else "--no-watch")
    # Do not relabel every position in a small batch. Keep at least half the
    # new rows available for outcome learning and the strict two-source mix.
    with raw.open(encoding="utf-8") as f:
        new_rows=sum(bool(line.strip()) for line in f)
    budget=min(budget,new_rows//2)
    analysed=raw
    if budget>0:
        analysed=stage("reanalysed.jsonl","reanalyse","--fsf",a.fsf,
                       "--threads",1,"--workers",min(a.workers or workers_auto(),budget),
                       "--hash-mb",32,"--nodes",a.nodes,"--multipv",8,
                       "--positions",budget,"--data",raw,"--seed",a.seed+1000+g,
                       *(["--evalfile",a.evalfile] if a.evalfile else []))
    old=[run/p for p in state["replay"]]
    # When returning to pure self-play, use raw trajectories, not FSF labels
    # retained in a reanalysed generation. Only one version of each is loaded.
    replay_paths=old+[analysed]
    if ratio==0:
        replay_paths=[p.with_name("selfplay.jsonl") if p.name=="reanalysed.jsonl" else p
                      for p in replay_paths]
    training_data=[*(a.teacher_data if ratio else []),*a.replay,*replay_paths[-a.replay_window:]]
    candidate=stage("candidate.pt","train","--data",*training_data,
                    "--resume",champion,"--teacher-fraction",ratio,"--strict-teacher-fraction",
                    "--train-positions",a.train_positions,"--validation-positions",a.validation_positions,
                    "--reanalysis-share",a.reanalysis_share,"--legacy-policy-weight",.25,
                    "--distill-weight",a.distill_weight,"--lr",a.lr,"--epochs",a.epochs,
                    "--batch",a.batch,"--patience",1,"--device",a.device,"--seed",a.seed+2000+g)
    result=stage("gate.json","arena",*base,"--model",candidate,"--opponent",champion,
                 "--visits",a.gate_visits,"--pairs",a.pairs,"--max-plies",a.max_plies,
                 "--arena-parallel",a.arena_parallel,"--screen-pairs",a.screen_pairs,
                 "--screen-visits",a.screen_visits,"--screen-min-score",a.screen_min_score,
                 "--seed",a.seed+10000+g)
    report=json.loads(result.read_text())
    promote=validated_promotion(report)
    next_ratio,stalls,reason=advance(ratio,state["stalls"],g,report,start=a.start_teacher,
        target_gen=a.target_gen,min_ratio=a.min_teacher,max_ratio=a.max_teacher,
        max_drop=a.max_drop,stall_patience=a.stall_patience,recovery_step=a.recovery_step)
    state=dict(state,generation=g,teacher_ratio=next_ratio,stalls=stalls,
               champion=str(candidate.relative_to(run)) if promote else state["champion"],
               promotions=state["promotions"]+int(promote),
               replay=[str(p.relative_to(run)) for p in (old+[analysed])[-a.replay_window:]],
               history=state["history"]+[dict(generation=g,teacher_fraction=ratio,next_teacher_fraction=next_ratio,
                  reanalysis_positions=budget,score=report.get("score"),promote=promote,decision=report.get("decision"),
                  reason=reason)])
    atomic_json(run/"state.json",state)
    if promote:atomic_copy(run/state["champion"],run/"champion.pt")
    print(f"GEN {g}: {reason}; next teacher={next_ratio:.2%}; promoted={promote}; champion={state['champion']}",flush=True)
    return state

def main(argv=None):
    p=parser();argv=list(sys.argv[1:] if argv is None else argv);a=p.parse_args(argv)
    run=path(a.run).resolve()
    extend=None
    if a.resume:
        scan=iter(argv)
        for arg in scan:
            if arg=="--run":next(scan,None)
            elif arg=="--generations":next(scan,None);extend=a.generations
            elif arg.startswith("--generations="):extend=a.generations
            elif arg=="--resume" or arg.startswith("--run="):pass
            else:p.error("resume uses saved settings: specify only --run, --resume and optional --generations")
        if not (run/"settings.json").is_file() or not (run/"state.json").is_file():
            p.error("no saved curriculum found")
    else:
        validate(p,a)
        if not a.champion or not a.teacher_data:p.error("new run requires --champion and --teacher-data")
        for k in ("champion","engine","fsf","evalfile"):
            v=getattr(a,k)
            if v:setattr(a,k,str(path(v).resolve()))
        a.teacher_data=[str(path(x).resolve()) for x in a.teacher_data]
        a.replay=[str(path(x).resolve()) for x in a.replay]
        if len(set(a.teacher_data+a.replay))!=len(a.teacher_data+a.replay):
            p.error("do not duplicate input datasets")
        for f in [a.champion,a.engine,a.fsf,*a.teacher_data,*a.replay,*([a.evalfile] if a.evalfile else [])]:
            if not Path(f).is_file():p.error(f"missing file: {f}")
        run.mkdir(parents=True,exist_ok=False)
    lock=run/"curriculum.lock"
    try:fd=os.open(lock,os.O_WRONLY|os.O_CREAT|os.O_EXCL)
    except FileExistsError:raise RuntimeError(f"another run may be active: {lock}; remove only after confirming it has stopped")
    try:
        with os.fdopen(fd,"w") as f:f.write(str(os.getpid()))
        if a.resume:
            a=argparse.Namespace(**json.loads((run/"settings.json").read_text()))
            validate(p,a)
            state=json.loads((run/"state.json").read_text())
            if any(signature(f)!=h for f,h in a.data_signatures.items()):
                raise RuntimeError("original teacher/replay dataset changed; start a separate run")
            if extend is not None:
                if extend<a.generations:p.error("--generations can only extend a saved run")
                a.generations=extend
                atomic_json(run/"settings.json",vars(a))
        else:
            a.run=str(run)
            a.workers=a.workers or workers_auto()
            a.data_signatures={f:signature(f) for f in a.teacher_data+a.replay}
            atomic_copy(Path(a.champion),run/"initial.pt")
            state=dict(generation=0,teacher_ratio=a.start_teacher,stalls=0,promotions=0,
                       champion="initial.pt",replay=[],history=[])
            atomic_json(run/"settings.json",vars(a))
            atomic_json(run/"state.json",state)
        # State is authoritative even if a crash interrupted the derived alias.
        atomic_copy(run/state["champion"],run/"champion.pt")
        def call(*args):
            cmd=[sys.executable,str(ROOT/"pipeline.py"),*map(str,args)]
            print("RUN",subprocess.list2cmdline(cmd),flush=True)
            subprocess.run(cmd,check=True,cwd=ROOT)
        while state["generation"]<a.generations:
            state=run_generation(a,run,state,call)
        print(f"CURRICULUM DONE: {run/'champion.pt'} promotions={state['promotions']} teacher={state['teacher_ratio']:.2%}",flush=True)
    finally:lock.unlink(missing_ok=True)

if __name__=="__main__":main()
