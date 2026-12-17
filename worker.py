# SPDX-License-Identifier: GPL-3.0-or-later
"""Long-lived rules and neural batch inference subprocess for Rust."""
import os,sys,json,traceback
import numpy as np
from common import features,index
from rules import inspect

class Worker:
    def __init__(self):
        self.net=None
        path=os.environ.get("JZ_MODEL","")
        if path:
            import torch
            from model import load_model
            self.torch=torch
            requested=os.environ.get("JZ_DEVICE","auto")
            self.device=("cuda" if torch.cuda.is_available() else "cpu") if requested=="auto" else requested
            self.net,_=load_model(path,self.device);self.net.eval()
        else:
            print("JZ: no checkpoint; uniform policy and zero value (debug only)",file=sys.stderr)
    def evaluate(self,positions):
        if not 0<len(positions)<=512:raise ValueError("invalid batch")
        results=[None]*len(positions); pending=[]; boards=[]; legals=[]
        for i,p in enumerate(positions):
            current,legal,v=inspect(p["fen"],p["moves"])
            if v is not None: results[i]=dict(legal=[],priors=[],value=v,terminal=True)
            else: pending.append(i);boards.append(features(current,p["moves"]));legals.append(legal)
        if pending and self.net:
            t=self.torch
            with t.inference_mode(),t.autocast(device_type=self.device.split(":")[0],dtype=t.float16,enabled=self.device.startswith("cuda")):
                logits,values=self.net(t.from_numpy(np.stack(boards)).to(self.device))
                probs=values.float().softmax(dim=1).cpu().numpy()
                logits=logits.float().cpu().numpy()
        for j,i in enumerate(pending):
            legal=legals[j]
            if self.net:
                a=logits[j,[index(m) for m in legal]].astype(np.float64)
                a=np.exp(a-a.max());prior=a/a.sum();value=float(probs[j,0]-probs[j,2])
            else: prior=np.full(len(legal),1/len(legal));value=0.
            p=positions[i]
            if p.get("noise"):
                rng=np.random.default_rng(p.get("seed",0))
                prior=.75*prior+.25*rng.dirichlet(np.full(len(legal),.30))
            results[i]=dict(legal=legal,priors=prior.tolist(),value=value,terminal=False)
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
