# SPDX-License-Identifier: GPL-3.0-or-later
"""UCI teacher adapter and batched Rust search client."""
import subprocess,os,sys,json,queue,threading,time
from pathlib import Path
from common import VARIANT
class Process:
    def __init__(self,args,env=None,timeout=180):
        self.p=subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=None,text=True,
                                encoding="utf-8",errors="replace",bufsize=1,env=env)
        self.q=queue.Queue();self.timeout=timeout
        def read():
            for line in self.p.stdout:self.q.put(line.rstrip("\r\n"))
            self.q.put(None)
        threading.Thread(target=read,daemon=True).start()
    def send(self,s):
        self.p.stdin.write(s+"\n");self.p.stdin.flush()
    def recv(self,timeout=None):
        try:l=self.q.get(timeout=self.timeout if timeout is None else timeout)
        except queue.Empty:raise TimeoutError("engine response timeout") from None
        if l is None:raise RuntimeError(f"engine exited: {self.p.poll()}")
        return l
    def until(self,predicate,limit=None):
        end=time.monotonic()+(self.timeout if limit is None else limit)
        while True:
            left=end-time.monotonic()
            if left<=0:raise TimeoutError("engine response deadline")
            l=self.recv(left)
            if predicate(l):return l
    def close(self):
        if self.p.poll() is None:
            try:self.p.terminate();self.p.wait(3)
            except subprocess.TimeoutExpired:self.p.kill();self.p.wait()
        self.p.stdin.close();self.p.stdout.close()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()

class Teacher(Process):
    def __init__(self,exe,threads=1,multipv=8,hash_mb=64,evalfile=None):
        super().__init__([str(exe)])
        self.multipv=multipv
        try:
            self.send("uci");self.until(lambda l:l=="uciok")
            for name,val in (("UCI_Variant",VARIANT),("Threads",threads),("Hash",hash_mb),("MultiPV",multipv)):
                self.send(f"setoption name {name} value {val}")
            if evalfile:self.send(f"setoption name EvalFile value {Path(evalfile).resolve()}")
            self.send("isready");self.until(lambda l:l=="readyok")
        except BaseException:self.close();raise
    def newgame(self):
        self.send("ucinewgame");self.send("isready");self.until(lambda l:l=="readyok")
    def analyse_single(self,fen,moves,nodes):
        if self.multipv==1:return self.analyse(fen,moves,nodes)
        self.send("setoption name MultiPV value 1")
        self.send("isready");self.until(lambda l:l=="readyok")
        try:return self.analyse(fen,moves,nodes)
        finally:
            # Do not rebuild or clear the engine; only restore its search option.
            self.send(f"setoption name MultiPV value {self.multipv}")
            self.send("isready");self.until(lambda l:l=="readyok")
    def analyse(self,fen,moves,nodes):
        self.send("position fen "+fen+(" moves "+" ".join(moves) if moves else ""))
        self.send(f"go nodes {int(nodes)}")
        bydepth={};deadline=time.monotonic()+self.timeout
        while True:
            left=deadline-time.monotonic()
            if left<=0:raise TimeoutError("FSF search deadline")
            l=self.recv(left);v=l.split()
            if v[:1]==["bestmove"]:
                if len(v)<2 or v[1] in ("0000","(none)"):return None,[]
                best=v[1]
                # Use one depth consistently, preferring the latest exact group
                # that actually contains the engine's final best move.
                for depth in sorted(bydepth,reverse=True):
                    group=list(bydepth[depth].values())
                    if any(p["move"]==best for p in group):return best,group
                return best,[]
            if v[:1]!=["info"] or any(x in v for x in ("lowerbound","upperbound")):continue
            try:
                d=int(v[v.index("depth")+1]);n=int(v[v.index("multipv")+1]) if "multipv" in v else 1
                score=v.index("score");kind=v[score+1];val=int(v[score+2]);move=v[v.index("pv")+1]
                if kind not in ("cp","mate"):continue
            except (ValueError,IndexError):continue
            bydepth.setdefault(d,{})[n]=dict(move=move,kind=kind,score=val,depth=d)

class Engine(Process):
    def __init__(self,exe,model,device="auto"):
        env=os.environ.copy()
        env.update(JZ_PYTHON=sys.executable,JZ_WORKER=str(Path(__file__).with_name("worker.py").resolve()),
                   JZ_MODEL=str(Path(model).resolve()) if model else "",JZ_DEVICE=device)
        super().__init__([str(Path(exe).resolve()),"--rpc"],env=env,timeout=600)
    def search(self,positions,visits,noise=False,seed=0):
        self.send(json.dumps(dict(positions=positions,visits=visits,noise=noise,seed=seed),separators=(",",":")))
        response=json.loads(self.recv())
        if "error" in response:raise RuntimeError(response["error"])
        if len(response["reports"])!=len(positions):raise RuntimeError("bad report batch")
        return response["reports"]
