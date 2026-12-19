# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations
import re, random, json, os, math, time, tempfile
from pathlib import Path
import numpy as np

VARIANT = "janggi"
START = "rnba1abnr/4k4/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/4K4/RNBA1ABNR w - - 0 1"
ACTION_SIZE = 8100
PLANES = 24
PIECES = "PNBRACKpnbrack"
MOVE = re.compile(r"([a-i])(10|[1-9])([a-i])(10|[1-9])\Z")

def amp_enabled(device):
    """FP32 by default; opt into CUDA FP16 autocast for benchmarks."""
    precision=os.environ.get("JZ_PRECISION","fp32").strip().lower()
    if precision not in ("fp32","fp16"):
        raise ValueError("JZ_PRECISION must be fp32 or fp16")
    return precision=="fp16" and str(device).startswith("cuda")

def index(move):
    m = MOVE.fullmatch(move)
    if not m: raise ValueError(f"invalid move: {move}")
    a, b, c, d = m.groups()
    return (9*(int(b)-1)+ord(a)-97)*90 + 9*(int(d)-1)+ord(c)-97

def from_index(i):
    if not 0 <= i < ACTION_SIZE: raise ValueError(i)
    def sq(s): return chr(97+s%9)+str(s//9+1)
    return sq(i//90)+sq(i%90)

def features(fen, moves=()):
    fields=fen.split()
    if len(fields)!=6 or fields[1] not in ("w","b"): raise ValueError("invalid FEN")
    planes=np.zeros((PLANES,10,9),dtype=np.float32)
    ranks=fields[0].split("/")
    if len(ranks)!=10: raise ValueError("invalid rank count")
    for r,rank in enumerate(reversed(ranks)):
        c=0
        for piece in rank:
            if piece.isdigit(): c+=int(piece)
            else:
                piece=piece.translate(str.maketrans("EHeh","BNbn")) if piece in "EHeh" else piece
                if piece not in PIECES or c>=9: raise ValueError("invalid piece or file")
                planes[PIECES.index(piece),r,c]=1; c+=1
        if c!=9: raise ValueError("invalid file count")
    planes[14].fill(float(fields[1]=="w"))
    planes[15].fill(min(200,max(0,int(fields[4])))/200)
    for j,m in enumerate(reversed(moves[-4:])):
        i=index(m)
        for k,s in enumerate((i//90,i%90)):
            planes[16+j*2+k,s//9,s%9]=1
    return planes

def start_fen(rng):
    def rank(upper):
        # Each wing independently chooses horse-elephant or elephant-horse.
        left=rng.choice(("nb","bn")); right=rng.choice(("bn","nb"))
        s="r"+left+"a1a"+right+"r"
        return s.upper() if upper else s
    f=START.split("/")
    f[0]=rank(False); f[-1]=rank(True)+" w - - 0 1"
    return "/".join(f)

def balanced_start_fens(rng):
    """One shuffled cycle of all 4 x 4 legal starting formations."""
    ranks=["r"+left+"a1a"+right+"r" for left in ("nb","bn") for right in ("bn","nb")]
    fens=[]
    for top in ranks:
        for bottom in ranks:
            f=START.split("/")
            f[0]=top;f[-1]=bottom.upper()+" w - - 0 1"
            fens.append("/".join(f))
    rng.shuffle(fens)
    return fens

def wdl(score, mate=False):
    if mate:
        if score==0: return [0.,0.,1.]
        return [1.,0.,0.] if score>0 else [0.,0.,1.]
    # Heuristic centipawn calibration, not an empirically estimated WDL model.
    v=math.tanh(score/450.)
    draw=0.30*(1-abs(v))
    return [(1-draw+v)/2,draw,(1-draw-v)/2]

def result_wdl(value):
    return [1.,0.,0.] if value>0 else [0.,0.,1.] if value<0 else [0.,1.,0.]

def stable_softmax(values, temperature=1.):
    a=np.asarray(values,dtype=np.float64)/temperature
    a=np.exp(a-a.max());return (a/a.sum()).tolist()

def replace_with_retry(src, dst, attempts=15):
    """Atomic replacement, tolerating transient Windows sharing violations."""
    for attempt in range(attempts):
        try:
            os.replace(src,dst)
            return
        except PermissionError as exc:
            if attempt==attempts-1:
                raise PermissionError(f"Cannot replace {dst}; close programs viewing the file. Staged data retained at {src}: {exc}") from exc
            if attempt==0:
                print(f"Temporary file lock: {dst}; retrying atomic save...",flush=True)
            time.sleep(min(1.5,.08*2**attempt))

def save_rows(path, rows):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+".tmp")
    # Write to a unique staging file, then publish a complete recovery
    # snapshot. An interrupted write cannot destroy a previous valid .tmp.
    fd,stage=tempfile.mkstemp(prefix=p.name+".",suffix=".staging",dir=p.parent)
    stage=Path(stage)
    try:
        with os.fdopen(fd,"w",encoding="utf-8") as f:
            for row in rows:f.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
            f.flush();os.fsync(f.fileno())
    except BaseException:
        stage.unlink(missing_ok=True)
        raise
    replace_with_retry(stage,tmp)
    replace_with_retry(tmp,p)

def load_rows(paths):
    for path in paths:
        with open(path,encoding="utf-8") as f:
            for line in f:
                if line.strip(): yield json.loads(line)
