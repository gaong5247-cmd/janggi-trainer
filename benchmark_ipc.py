# SPDX-License-Identifier: GPL-3.0-or-later
"""Compare identical root-position batches with/without optimized IPC caches."""
import argparse, json, os, random, time
from pathlib import Path
from unittest.mock import patch
from common import balanced_start_fens
from clients import Engine
from rules import inspect

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine",required=True)
    p.add_argument("--baseline-engine",help="Optional original executable; defaults to the supplied engine")
    p.add_argument("--model",required=True)
    p.add_argument("--device",default="auto")
    p.add_argument("--parallel",type=int,default=32)
    p.add_argument("--rounds",type=int,default=8)
    p.add_argument("--visits",type=int,default=8)
    p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    if not 1<=a.parallel<=512 or a.rounds<1 or a.visits<2:p.error("invalid benchmark budget")
    for f in (a.engine,a.baseline_engine or a.engine,a.model):
        if not Path(f).is_file():p.error(f"missing file: {f}")
    rng=random.Random(a.seed)
    queue=[]
    roots=[]
    for _ in range(a.parallel):
        if not queue:queue=balanced_start_fens(rng)
        roots.append(dict(fen=queue.pop(),moves=[]))
    workloads=[];reference=[]
    def measure(optimized):
        env={"JZ_RUST_EVAL_CACHE":"4096" if optimized else "0",
             "JZ_FULL_LOGITS":"0" if optimized else "1","JZ_IPC_PROFILE":"1"}
        exe=a.engine if optimized else a.baseline_engine or a.engine
        reports=[];elapsed=0.;count=0
        with patch.dict(os.environ,env),Engine(exe,a.model,a.device) as engine:
            # One independent warm-up; keep its time out of the timed section.
            engine.search([dict(fen=roots[0]["fen"],moves=[])],a.visits,False,a.seed)
            for i in range(a.rounds):
                if not optimized:
                    batch=[dict(fen=g["fen"],moves=list(g["moves"])) for g in roots]
                    workloads.append(batch)
                else:batch=workloads[i]
                start=time.perf_counter()
                result=engine.search(batch,a.visits,False,a.seed+i)
                elapsed+=time.perf_counter()-start;count+=len(batch)
                reports.extend(result)
                if not optimized:
                    for g,r in zip(roots,result):
                        if not r["bestmove"]:g["moves"]=[];continue
                        g["moves"].append(r["bestmove"])
                        if inspect(g["fen"],g["moves"])[2] is not None:g["moves"]=[]
        return dict(positions=count,seconds=elapsed,ply_per_second=count/elapsed),reports
    baseline,reference=measure(False)
    optimized,result=measure(True)
    agreement=sum(a["bestmove"]==b["bestmove"] for a,b in zip(reference,result))
    print(json.dumps(dict(baseline=baseline,optimized=optimized,
                          speedup=baseline["seconds"]/optimized["seconds"],
                          bestmove_agreement=agreement/len(reference),
                          baseline_executable=a.baseline_engine or a.engine,
                          note="Same root positions and visits; GPU batching can change floating-point rounding. Without --baseline-engine this compares cache/gather toggles, not the old Rust buffering."),indent=2),flush=True)
if __name__=="__main__":main()
