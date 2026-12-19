# SPDX-License-Identifier: GPL-3.0-or-later
"""Run a fresh experiment. Each generation is saved separately."""
import argparse,sys,subprocess,json,shutil
from pathlib import Path
from common import replace_with_retry
from viewer import default_watch

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--engine",required=True);p.add_argument("--fsf",required=True);p.add_argument("--evalfile")
    p.add_argument("--run",required=True);p.add_argument("--resume-teacher",action="store_true",help="continue a run interrupted before initial training");p.add_argument("--teacher-multipv",type=int,default=8);p.add_argument("--teacher-positions",type=int,default=20000)
    p.add_argument("--teacher-nodes",type=int,default=2000);p.add_argument("--arena-nodes",type=int,default=2000)
    p.add_argument("--threads",type=int,default=2,help="FSF arena threads");p.add_argument("--teacher-workers","--workers",type=int,default=0);p.add_argument("--teacher-threads",type=int,default=1);p.add_argument("--teacher-hash-mb",type=int,default=32);p.add_argument("--generations",type=int,default=5)
    p.add_argument("--selfplay-games",type=int,default=64);p.add_argument("--parallel",type=int,default=16)
    p.add_argument("--visits",type=int,default=128);p.add_argument("--pairs",type=int,default=20)
    p.add_argument("--epochs",type=int,default=3);p.add_argument("--batch",type=int,default=128)
    p.add_argument("--device",default="auto");p.add_argument("--seed",type=int,default=42)
    p.add_argument("--watch",action=argparse.BooleanOptionalAction,default=default_watch(),help="show a live self-play board")
    p.add_argument("--arena-parallel",type=int,default=16);p.add_argument("--sequential-gate",action="store_true");p.add_argument("--screen-pairs",type=int,default=0);p.add_argument("--screen-visits",type=int,default=8);p.add_argument("--screen-min-score",type=float,default=.55)
    a=p.parse_args();run=Path(a.run).resolve()
    if a.resume_teacher:
        if not run.is_dir():p.error("--resume-teacher needs an existing run directory")
        if (run/"champion.pt").exists() or (run/"teacher_arena_000.json").exists() or any(run.glob("gen_*")):
            p.error("--resume-teacher only supports runs interrupted before the initial model was saved")
    else:run.mkdir(parents=True,exist_ok=False)
    cli=Path(__file__).with_name("pipeline.py")
    def invoke(*args):
        cmd=[sys.executable,str(cli),*map(str,args)]
        print("RUN",subprocess.list2cmdline(cmd),flush=True);subprocess.run(cmd,check=True)
    fsf=["--fsf",a.fsf,"--threads",a.threads]+(["--evalfile",a.evalfile] if a.evalfile else [])
    engine=["--engine",a.engine,"--visits",a.visits,"--device",a.device]
    train=["--epochs",a.epochs,"--batch",a.batch,"--device",a.device]
    teacher=run/"teacher.jsonl";champion=run/"champion.pt"
    invoke("teacher",*fsf,"--threads",a.teacher_threads,"--workers",a.teacher_workers,"--hash-mb",a.teacher_hash_mb,"--nodes",a.teacher_nodes,"--multipv",a.teacher_multipv,"--positions",a.teacher_positions,"--seed",a.seed,"--out",teacher,*(["--resume-data"] if a.resume_teacher else []))
    invoke("train",*train,"--data",teacher,"--seed",a.seed,"--out",champion)
    invoke("arena",*engine,*fsf,"--model",champion,"--nodes",a.arena_nodes,"--pairs",a.pairs,"--seed",a.seed,"--out",run/"teacher_arena_000.json")
    replay=[]
    for g in range(1,a.generations+1):
        folder=run/f"gen_{g:03}";folder.mkdir()
        data=folder/"selfplay.jsonl";candidate=folder/"candidate.pt"
        invoke("selfplay",*engine,"--model",champion,"--games",a.selfplay_games,"--parallel",a.parallel,"--seed",a.seed+g,"--out",data,"--watch" if a.watch else "--no-watch")
        replay.append(data)
        fraction=[.30,.15,.05][g-1] if g<=3 else 0.
        invoke("train",*train,"--data",teacher,*replay[-4:],"--resume",champion,"--teacher-fraction",fraction,
               "--seed",a.seed+g,"--out",candidate)
        report=folder/"gate.json"
        invoke("arena",*engine,"--model",candidate,"--opponent",champion,"--pairs",a.pairs,"--seed",a.seed+10000+g,"--out",report,"--arena-parallel",a.arena_parallel,"--screen-pairs",a.screen_pairs,"--screen-visits",a.screen_visits,"--screen-min-score",a.screen_min_score,*(["--sequential"] if a.sequential_gate else []))
        if json.loads(report.read_text())["promote"]:
            shutil.copyfile(champion,folder/"previous_champion.pt")
            tmp=run/"champion.tmp";shutil.copyfile(candidate,tmp);replace_with_retry(tmp,champion)
            print(f"GEN {g}: promoted",flush=True)
        else:print(f"GEN {g}: rejected; retaining champion",flush=True)
        invoke("arena",*engine,*fsf,"--model",champion,"--nodes",a.arena_nodes,"--pairs",a.pairs,"--seed",a.seed,"--out",folder/"teacher_arena.json")
if __name__=="__main__":main()
