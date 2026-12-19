# SPDX-License-Identifier: GPL-3.0-or-later
"""Run a quality-focused candidate generation without modifying its Champion."""
import argparse,datetime,json,os,secrets,subprocess,sys
from pathlib import Path
from windows_launcher import read_settings,path

ROOT=Path(__file__).resolve().parent

def cpu_workers():
    count=getattr(os,"process_cpu_count",os.cpu_count)() or 1
    if hasattr(os,"sched_getaffinity"):count=min(count,len(os.sched_getaffinity(0)))
    return max(1,count)

def parser():
    c=read_settings()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--champion",required=True,help="Read-only starting checkpoint (expertlow.pt)")
    p.add_argument("--teacher-data",required=True)
    p.add_argument("--replay",nargs="*",default=[],help="Optional distinct older self-play/reanalysed JSONL files")
    p.add_argument("--engine",default=str(path(c["engine"])))
    p.add_argument("--fsf",default=str(path(c["fsf"])))
    p.add_argument("--evalfile",default=c["evalfile"] or None)
    p.add_argument("--run",default=None)
    p.add_argument("--device",default=c["device"])
    p.add_argument("--games",type=int,default=128)
    p.add_argument("--parallel",type=int,default=32)
    p.add_argument("--visits",type=int,default=8)
    p.add_argument("--deep-visits",type=int,default=32)
    p.add_argument("--deep-fraction",type=float,default=.15)
    p.add_argument("--temperature-plies",type=int,default=40)
    p.add_argument("--max-plies",type=int,default=320)
    p.add_argument("--positions",type=int,default=4096)
    p.add_argument("--workers",type=int,default=0,help="0 uses all logical CPU workers, one FSF thread each")
    p.add_argument("--nodes",type=int,default=2000)
    p.add_argument("--teacher-fraction",type=float,default=.30)
    p.add_argument("--lr",type=float,default=.0001)
    p.add_argument("--epochs",type=int,default=3)
    p.add_argument("--batch",type=int,default=64)
    p.add_argument("--patience",type=int,default=1)
    p.add_argument("--distill-weight",type=float,default=.2)
    p.add_argument("--cheap-policy-weight",type=float,default=.05)
    p.add_argument("--legacy-policy-weight",type=float,default=.25)
    p.add_argument("--pairs",type=int,default=24)
    p.add_argument("--gate-visits",type=int,default=16)
    p.add_argument("--screen-pairs",type=int,default=6)
    p.add_argument("--screen-visits",type=int,default=8)
    p.add_argument("--screen-min-score",type=float,default=.55)
    p.add_argument("--arena-parallel",type=int,default=32)
    p.add_argument("--seed",type=int,default=None,help="random each run unless explicitly set")
    p.add_argument("--watch",action="store_true")
    return p

def main(argv=None):
    p=parser();a=p.parse_args(argv)
    if a.seed is None:a.seed=secrets.randbelow(2**31-10001)
    for key in ("games","parallel","visits","max_plies","positions","nodes","epochs","batch","pairs","gate_visits","screen_visits","arena_parallel"):
        if getattr(a,key)<=0:p.error(f"--{key.replace('_','-')} must be positive")
    if a.workers<0 or a.patience<0 or a.temperature_plies<0 or a.visits<2 or a.gate_visits<2 or a.screen_visits<2 or a.lr<=0 or not 1<=a.parallel<=512 or not 2<=a.arena_parallel<=512 or a.arena_parallel%2:p.error("invalid worker, training or search budget")
    if not 0<=a.deep_fraction<=1 or (a.deep_fraction and a.deep_visits<=a.visits):p.error("invalid deep search budget")
    if not 0<a.teacher_fraction<1:p.error("teacher fraction must be in (0,1)")
    if any(not 0<=getattr(a,k)<=1 for k in ("distill_weight","cheap_policy_weight","legacy_policy_weight","screen_min_score")):p.error("weights and screen score must be in [0,1]")
    if a.screen_pairs<0 or (a.screen_pairs and a.screen_visits>a.gate_visits):p.error("invalid screening budget")
    champion=path(a.champion).resolve();teacher=path(a.teacher_data).resolve()
    engine=path(a.engine).resolve();fsf=path(a.fsf).resolve()
    replay=[path(x).resolve() for x in a.replay]
    if len(set([teacher,*replay]))!=1+len(replay):p.error("do not supply duplicate input data paths")
    for f in [champion,teacher,engine,fsf,*replay,*([path(a.evalfile)] if a.evalfile else [])]:
        if not f.is_file():p.error(f"missing file: {f}")
    stamp=datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run=path(a.run or f"runs/expert_next_{stamp}").resolve()
    run.mkdir(parents=True,exist_ok=False)
    data=run/"selfplay.jsonl";analysed=run/"reanalysed.jsonl";candidate=run/"candidate.pt";report=run/"gate.json"
    workers=min(a.workers or cpu_workers(),a.positions)
    settings=dict(vars(a),champion=str(champion),run=str(run),workers=workers)
    (run/"settings.json").write_text(json.dumps(settings,indent=2),encoding="utf-8")
    def invoke(*args):
        cmd=[sys.executable,str(ROOT/"pipeline.py"),*map(str,args)]
        print("RUN",subprocess.list2cmdline(cmd),flush=True)
        subprocess.run(cmd,check=True,cwd=ROOT)
    print(f"CHAMPION (read-only): {champion}\nRUN DIRECTORY: {run}",flush=True)
    invoke("selfplay","--engine",engine,"--model",champion,"--device",a.device,"--games",a.games,
           "--parallel",a.parallel,"--visits",a.visits,"--deep-visits",a.deep_visits,"--deep-fraction",a.deep_fraction,
           "--cheap-policy-weight",a.cheap_policy_weight,"--balanced-openings","--temperature-plies",a.temperature_plies,
           "--max-plies",a.max_plies,"--seed",a.seed,"--out",data,"--watch" if a.watch else "--no-watch")
    invoke("reanalyse","--fsf",fsf,"--threads",1,"--workers",workers,"--hash-mb",32,"--nodes",a.nodes,
           "--positions",a.positions,"--multipv",8,"--seed",a.seed+1,"--data",data,*replay,
           "--out",analysed,*(["--evalfile",path(a.evalfile)] if a.evalfile else []))
    invoke("train","--data",teacher,analysed,"--resume",champion,"--teacher-fraction",a.teacher_fraction,
           "--distill-weight",a.distill_weight,"--legacy-policy-weight",a.legacy_policy_weight,"--lr",a.lr,
           "--epochs",a.epochs,"--batch",a.batch,"--patience",a.patience,"--device",a.device,
           "--seed",a.seed+2,"--out",candidate)
    invoke("arena","--engine",engine,"--model",candidate,"--opponent",champion,"--device",a.device,
           "--visits",a.gate_visits,"--pairs",a.pairs,"--max-plies",a.max_plies,"--arena-parallel",a.arena_parallel,
           "--screen-pairs",a.screen_pairs,"--screen-visits",a.screen_visits,"--screen-min-score",a.screen_min_score,
           "--seed",a.seed+10000,"--out",report)
    result=json.loads(report.read_text(encoding="utf-8"))
    print(f"GATE: {result.get('decision')} eligible_for_promotion={result.get('promote')}\n"
          f"CANDIDATE: {candidate}\nCHAMPION UNCHANGED: {champion}",flush=True)

if __name__=="__main__":main()
