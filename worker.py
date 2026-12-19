# SPDX-License-Identifier: GPL-3.0-or-later
"""Long-lived rules and neural batch inference subprocess for Rust."""
import os,sys,json,traceback,time
from collections import OrderedDict
import numpy as np
from common import features,index,amp_enabled
from rules import inspect

class Worker:
    def __init__(self):
        self.net=None
        # Exact initial FEN + full move sequence: repetitions and history planes
        # remain distinct. Never cache randomized root noise.
        self.cache=OrderedDict()
        self.cache_limit=max(0,min(65536,int(os.environ.get("JZ_EVAL_CACHE","8192"))))
        self.requests=self.hits=self.neural=0
        self.last_log=time.monotonic()
        path=os.environ.get("JZ_MODEL","")
        if path:
            import torch
            from model import load_model
            self.torch=torch
            requested=os.environ.get("JZ_DEVICE","auto")
            self.device=("cuda" if torch.cuda.is_available() else "cpu") if requested=="auto" else requested
            self.amp=amp_enabled(self.device)
            self.net,_=load_model(path,self.device);self.net.eval()
            print(f"JZ: inference device={self.device} precision={'fp16' if self.amp else 'fp32'} cache={self.cache_limit}",file=sys.stderr,flush=True)
        else:
            print("JZ: no checkpoint; uniform policy and zero value (debug only)",file=sys.stderr)
    def evaluate(self,positions):
        if not 0<len(positions)<=512:raise ValueError("invalid batch")
        keys=[(p["fen"],tuple(p["moves"])) for p in positions]
        resolved={};pending=[];boards=[];legals=[]
        for key in keys:
            self.requests+=1
            if key in resolved:
                self.hits+=1
                continue
            if key in self.cache:
                self.hits+=1
                self.cache.move_to_end(key)
                resolved[key]=self.cache[key]
                continue
            fen,moves=key
            current,legal,v=inspect(fen,list(moves))
            if v is not None:
                resolved[key]=dict(legal=[],priors=[],value=v,terminal=True)
            else:
                # Mark pending immediately so identical positions in the same
                # batch use just one neural evaluation.
                resolved[key]=None
                pending.append(key);boards.append(features(current,moves));legals.append(legal)
        if pending and self.net:
            t=self.torch
            with t.inference_mode(),t.autocast(device_type=self.device.split(":")[0],dtype=t.float16,enabled=self.amp):
                logits,values=self.net(t.from_numpy(np.stack(boards)).to(self.device))
                probs=values.float().softmax(dim=1).cpu().numpy()
                logits=logits.float().cpu().numpy()
            self.neural+=len(pending)
        for j,key in enumerate(pending):
            legal=legals[j]
            if self.net:
                a=logits[j,[index(m) for m in legal]].astype(np.float64)
                a=np.exp(a-a.max());prior=a/a.sum();value=float(probs[j,0]-probs[j,2])
            else: prior=np.full(len(legal),1/len(legal));value=0.
            resolved[key]=dict(legal=legal,priors=prior.tolist(),value=value,terminal=False)
        if self.cache_limit:
            for key,res in resolved.items():
                self.cache[key]=res
                self.cache.move_to_end(key)
            while len(self.cache)>self.cache_limit:self.cache.popitem(last=False)
        results=[]
        for p,key in zip(positions,keys):
            res=resolved[key]
            if p.get("noise") and not res["terminal"]:
                rng=np.random.default_rng(p.get("seed",0))
                prior=.75*np.asarray(res["priors"])+.25*rng.dirichlet(np.full(len(res["legal"]),.30))
                res=dict(res,priors=prior.tolist())
            results.append(res)
        now=time.monotonic()
        if now-self.last_log>=15:
            print(f"JZ: eval requests={self.requests} neural={self.neural} cache hits={self.hits} ({self.hits/max(1,self.requests):.1%})",file=sys.stderr,flush=True)
            self.last_log=now
        return results

def main():
    w=Worker()
    for line in sys.stdin:
        try:
            obj=json.loads(line)
            res={"evaluations":w.evaluate(obj["positions"])}
        except Exception as e:
            traceback.print_exc(file=sys.stderr);res={"error":str(e)}
        print(json.dumps(res,allow_nan=False),flush=True)
if __name__=="__main__": main()
