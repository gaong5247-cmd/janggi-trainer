# SPDX-License-Identifier: GPL-3.0-or-later
"""Windows batch entry points; standard-library only until the venv is ready."""
from __future__ import annotations
import argparse
import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
PYTHON = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
SETTINGS = ROOT / "config.local.json"
FSF_RELEASES = "https://github.com/fairy-stockfish/Fairy-Stockfish/releases"
JZ_SOURCE = "https://github.com/gaong5247-cmd/Janggi-zero.git"
DEFAULTS = {
    "fsf": "engines/fairy-stockfish.exe", "engine": "../Janggi-zero/target/release/janggi-zero.exe",
    "evalfile": "", "device": "auto", "teacher_positions": 20000, "teacher_nodes": 2000,
    "threads": 2, "teacher_workers": 0, "teacher_threads": 1, "teacher_hash_mb": 32, "multipv": 8, "epochs": 3, "batch": 128, "visits": 128,
    "games": 64, "parallel": 16, "pairs": 20, "generations": 5,
    "teacher_fraction": 0.30, "teacher_data": "data/teacher.jsonl",
    "selfplay_data": "data/selfplay.jsonl", "champion": "runs/champion.pt",
    "candidate": "runs/candidate.pt",
}

def path(value):
    p = Path(os.path.expandvars(str(value))).expanduser()
    return p if p.is_absolute() else ROOT / p

def read_settings():
    data = dict(DEFAULTS)
    if SETTINGS.exists():
        local = json.loads(SETTINGS.read_text(encoding="utf-8"))
        unknown = set(local) - set(DEFAULTS)
        if unknown: raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        data.update(local)
    return data

def write_settings(data):
    tmp = SETTINGS.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(SETTINGS)
    print(f"Settings saved: {SETTINGS}", flush=True)

def run(argv, **kwargs):
    argv = [str(x) for x in argv]
    print(">", subprocess.list2cmdline(argv), flush=True)
    return subprocess.run(argv, cwd=ROOT, check=True, **kwargs)

def require_venv():
    if not PYTHON.is_file(): raise RuntimeError("Run install.bat first.")
    return PYTHON

def has_gpu():
    smi = shutil.which("nvidia-smi")
    if not smi: return False
    try:
        return subprocess.run([smi, "-L"], capture_output=True, text=True, timeout=10).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False

def install(args):
    p=argparse.ArgumentParser(description="Install into a private .venv; no system Python changes.")
    p.add_argument("mode", nargs="?", choices=("auto","cpu","cuda","cu126","cu128"), default="auto")
    a=p.parse_args(args)
    if not (3,10)<=sys.version_info[:2]<=(3,13):
        raise RuntimeError("Use Python 3.11 or 3.12 x64 (recommended).")
    if not PYTHON.exists(): run([sys.executable, "-m", "venv", VENV])
    run([PYTHON, "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"])
    mode=a.mode
    if mode=="auto": mode="cu128" if has_gpu() else "cpu"
    if mode=="cuda": mode="cu128"
    index=f"https://download.pytorch.org/whl/{mode}"
    probe=subprocess.run([str(PYTHON),"-c","import torch; print(torch.version.cuda or 'cpu')"],
                         cwd=ROOT,capture_output=True,text=True)
    wanted={"cpu":"cpu","cu126":"12.6","cu128":"12.8"}[mode]
    current=probe.stdout.strip() if probe.returncode==0 else ""
    if current!=wanted:
        # Switching CPU/CUDA distributions requires replacing the installed wheel.
        flags=["--force-reinstall"] if current else []
        run([PYTHON,"-m","pip","install","--upgrade",*flags,"torch","--index-url",index])
    run([PYTHON,"-m","pip","install","-r",ROOT/"requirements.txt"])
    run([PYTHON,"-c","import numpy, pyffish, torch; print('torch:',torch.__version__,'CUDA:',torch.version.cuda,'available:',torch.cuda.is_available()); assert 'janggi' in pyffish.variants()"])
    if mode!="cpu":
        run([PYTHON,"-c","import torch; assert torch.cuda.is_available(), 'CUDA wheel installed, but GPU/driver unavailable'; print(torch.cuda.get_device_name(0)); print(torch.ones(1,device='cuda')+1)"])
    if not SETTINGS.exists(): write_settings(dict(DEFAULTS))
    print("Installation complete. Run doctor.bat, then setup_engines.bat if engine files are missing.")

def configure(args):
    p=argparse.ArgumentParser(description="Edit local paths/settings (no arguments: interactive).")
    p.add_argument("--fsf");p.add_argument("--engine");p.add_argument("--evalfile");p.add_argument("--device",choices=["auto","cpu","cuda"])
    p.add_argument("--show",action="store_true")
    a=p.parse_args(args); c=read_settings()
    if a.show: print(json.dumps(c,indent=2)); return
    if not args:
        print("Enter a path without surrounding quotes; Enter keeps the current setting.")
        for key in ("fsf","engine","evalfile","device"):
            s=input(f"{key} [{c[key]}]: ").strip().strip('"')
            if s: c[key]="" if key=="evalfile" and s.lower()=="none" else s
        if c["device"] not in ("auto","cpu","cuda"): raise ValueError("device must be auto, cpu or cuda")
    else:
        for key in ("fsf","engine","evalfile","device"):
            v=getattr(a,key)
            if v is not None: c[key]=v
    write_settings(c)

def get_fsf(args):
    p=argparse.ArgumentParser(description="Download compatible large-board FSF from its official GitHub release.")
    p.add_argument("--force",action="store_true");a=p.parse_args(args)
    c=read_settings();target=path("engines/fairy-stockfish.exe")
    if target.exists() and not a.force:
        c["fsf"]=str(target.relative_to(ROOT));write_settings(c)
        print(f"Already exists: {target}");return
    api="https://api.github.com/repos/fairy-stockfish/Fairy-Stockfish/releases/latest"
    headers={"User-Agent":"JanggiZero-trainer","Accept":"application/vnd.github+json"}
    with urllib.request.urlopen(urllib.request.Request(api,headers=headers),timeout=30) as response:
        release=json.load(response)
    assets=release.get("assets",[])
    # Exact compatible official executable only; never select an arbitrary asset.
    asset=next((a for a in assets if a["name"].lower()=="fairy-stockfish-largeboard_x86-64.exe"),None)
    if asset is None:
        raise RuntimeError(f"No compatible standalone asset in latest release. Download the largeboard Windows executable manually: {FSF_RELEASES}")
    url=asset["browser_download_url"]
    prefix="https://github.com/fairy-stockfish/Fairy-Stockfish/releases/download/"
    if not url.startswith(prefix): raise RuntimeError("Unexpected release asset URL")
    target.parent.mkdir(parents=True,exist_ok=True);tmp=target.with_suffix(".download")
    try:
        with urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"JanggiZero-trainer"}),timeout=90) as response, tmp.open("wb") as f:
            shutil.copyfileobj(response,f)
        if tmp.stat().st_size!=asset.get("size") or tmp.stat().st_size<1024:
            raise RuntimeError("Release asset size verification failed")
        with tmp.open("rb") as f:
            if f.read(2)!=b"MZ": raise RuntimeError("Not a Windows executable")
        # GitHub reports a SHA256 digest for newer assets; verify when provided.
        digest=asset.get("digest")
        if digest:
            import hashlib
            if digest != "sha256:"+hashlib.sha256(tmp.read_bytes()).hexdigest():
                raise RuntimeError("Release SHA256 mismatch")
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)
    c["fsf"]=str(target.relative_to(ROOT));write_settings(c)
    print("Downloaded official FSF",release.get("tag_name"),target)
    print("Optional: configure a compatible janggi NNUE file using configure.bat.")

def build_engine(args):
    p=argparse.ArgumentParser(description="Build Rust Janggi-zero in a sibling or local cloned checkout.")
    p.add_argument("--source");a=p.parse_args(args);c=read_settings()
    cargo=shutil.which("cargo")
    if not cargo: raise RuntimeError("Install Rust from https://rustup.rs or use the GitHub Actions Windows executable.")
    source=path(a.source) if a.source else ROOT.parent/"Janggi-zero"
    if not (source/"Cargo.toml").is_file() and not a.source:
        source=ROOT/"engines"/"Janggi-zero-src"
        if not source.exists():
            git=shutil.which("git")
            if not git: raise RuntimeError("Install Git or place the Janggi-zero source in a sibling folder.")
            source.parent.mkdir(parents=True,exist_ok=True)
            run([git,"clone",JZ_SOURCE,source])
    manifest=source/"Cargo.toml"
    if not manifest.is_file(): raise RuntimeError(f"Cargo.toml not found: {manifest}")
    run([cargo,"test","--manifest-path",manifest])
    run([cargo,"build","--release","--manifest-path",manifest,"--target-dir",source/"target"])
    exe=source/"target/release"/("janggi-zero.exe" if os.name=="nt" else "janggi-zero")
    if not exe.is_file(): raise RuntimeError(f"Build completed but missing {exe}")
    c["engine"]=str(exe);write_settings(c)

def setup_engines(args):
    p=argparse.ArgumentParser(description="Set up missing compatible engines.")
    p.add_argument("--download-fsf",action="store_true",help="download from official release")
    p.add_argument("--build",action="store_true",help="build Janggi-zero, cloning its repository if needed")
    a=p.parse_args(args)
    if not args:
        print("This setup can download Fairy-Stockfish and build your Rust engine.")
        a.download_fsf=input("Download official FSF if missing? [y/N] ").strip().lower()=="y"
        a.build=input("Build Janggi-zero if missing? [y/N] ").strip().lower()=="y"
    c=read_settings()
    if a.download_fsf and not path(c["fsf"]).is_file(): get_fsf([])
    c=read_settings()
    if a.build and not path(c["engine"]).is_file(): build_engine([])
    print("Engine setup finished. Run configure.bat to set custom executable/model paths.")
    doctor(["--allow-missing-engines"])

def doctor(args):
    p=argparse.ArgumentParser(description="Check dependencies, CUDA, rules and engine paths.")
    p.add_argument("--allow-missing-engines",action="store_true");a=p.parse_args(args)
    c=read_settings()
    print("Python:",require_venv())
    run([PYTHON,"-c","import numpy,pyffish,torch; print('NumPy:',numpy.__version__); print('PyTorch:',torch.__version__); print('CUDA runtime:',torch.version.cuda); print('CUDA available:',torch.cuda.is_available()); print('GPU:',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'); print('VRAM GiB:', round(torch.cuda.get_device_properties(0).total_memory/2**30,2) if torch.cuda.is_available() else '-'); assert 'janggi' in pyffish.variants()"])
    if c["device"]=="cuda":
        run([PYTHON,"-c","import torch; assert torch.cuda.is_available(), 'Configured CUDA is unavailable'"])
    missing=[]
    for key in ("fsf","engine","evalfile","champion"):
        if not c[key]:
            print(f"{key}: not configured (optional)");continue
        f=path(c[key]);exists=f.is_file();print(f"{key}: {'OK' if exists else 'MISSING'} - {f}")
        if not exists and key in ("fsf","engine","evalfile"):missing.append(key)
    if missing:
        print("Use setup_engines.bat or configure.bat for missing files.")
        if not a.allow_missing_engines: raise RuntimeError("Missing: "+", ".join(missing))
    if path(c["fsf"]).is_file():
        res=subprocess.run([str(path(c["fsf"]))],input="uci\nquit\n",capture_output=True,text=True,cwd=ROOT,timeout=20)
        if res.returncode or "uciok" not in res.stdout.lower() or not any("uci_variant" in l.lower() and "janggi" in l.lower() for l in res.stdout.splitlines()):
            raise RuntimeError("Configured FSF does not advertise Janggi. Use a LARGEBOARDS build.")
        print("FSF UCI/Janggi handshake: OK")

def arguments(config, command):
    c=config
    teacher=["--fsf",path(c["fsf"]),"--threads",c["threads"]]+(["--evalfile",path(c["evalfile"])] if c["evalfile"] else [])
    engine=["--engine",path(c["engine"]),"--device",c["device"],"--visits",c["visits"]]
    train=["--device",c["device"],"--epochs",c["epochs"],"--batch",c["batch"]]
    pipeline=ROOT/"pipeline.py"
    data=path(c["teacher_data"]);own=path(c["selfplay_data"])
    champion=path(c["champion"]);candidate=path(c["candidate"])
    if command=="teacher": return [pipeline,"teacher",*teacher,"--threads",c["teacher_threads"],"--workers",c["teacher_workers"],"--hash-mb",c["teacher_hash_mb"],"--positions",c["teacher_positions"],"--nodes",c["teacher_nodes"],"--multipv",c["multipv"],"--out",data]
    if command=="reanalyse": return [pipeline,"reanalyse",*teacher,"--threads",c["teacher_threads"],"--workers",max(1,c["teacher_workers"] or 4),"--hash-mb",c["teacher_hash_mb"],"--nodes",c["teacher_nodes"],"--multipv",c["multipv"],"--data",own,"--out",ROOT/"data"/"reanalysed.jsonl"]
    if command=="train": return [pipeline,"train",*train,"--data",data,"--out",champion]
    if command=="selfplay": return [pipeline,"selfplay",*engine,"--model",champion,"--games",c["games"],"--parallel",c["parallel"],"--out",own]
    if command=="train_next": return [pipeline,"train",*train,"--data",data,own,"--resume",champion,"--teacher-fraction",c["teacher_fraction"],"--out",candidate]
    if command=="arena": return [pipeline,"arena",*engine,*teacher,"--model",champion,"--nodes",c["teacher_nodes"],"--pairs",c["pairs"],"--out",ROOT/"runs"/"fsf-arena.json"]
    if command=="gate": return [pipeline,"arena",*engine,"--model",candidate,"--opponent",champion,"--pairs",c["pairs"],"--out",ROOT/"runs"/"gate.json"]
    if command=="cycle":
        stamp=datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        return [ROOT/"run_cycle.py",*engine,*teacher,"--run",ROOT/"runs"/stamp,"--teacher-positions",c["teacher_positions"],"--teacher-nodes",c["teacher_nodes"],"--teacher-multipv",c["multipv"],"--teacher-workers",c["teacher_workers"],"--teacher-threads",c["teacher_threads"],"--teacher-hash-mb",c["teacher_hash_mb"],"--arena-nodes",c["teacher_nodes"],"--generations",c["generations"],"--selfplay-games",c["games"],"--parallel",c["parallel"],"--pairs",c["pairs"],"--epochs",c["epochs"],"--batch",c["batch"]]
    raise ValueError(command)

def launch(command,args):
    require_venv()
    c=read_settings();default=arguments(c,command);argv=[str(x) for x in default]+args
    if "--help" in args or "-h" in args:run([PYTHON,*argv]);return
    # Explicit protection against overwriting earlier data and checkpoints.
    overwrite="--overwrite" in args
    if overwrite:argv=[x for x in argv if x!="--overwrite"]
    def last(flag):
        for i in range(len(argv)-1,-1,-1):
            x=argv[i]
            if x.startswith(flag+"="):return x.split("=",1)[1]
            if x==flag:
                if i+1==len(argv):raise ValueError(f"Missing value for {flag}")
                return argv[i+1]
        return None
    for flag in ("--engine","--fsf","--model","--opponent","--resume","--evalfile"):
        f=last(flag)
        if f is not None and not path(f).is_file():raise RuntimeError(f"Missing {flag}: {path(f)}")
    f=last("--out")
    if f is not None and path(f).exists() and not overwrite and not (command=="teacher" and "--resume-data" in argv):
        raise RuntimeError(f"Output already exists: {path(f)}. Use a new --out path or --overwrite.")
    run([PYTHON,*argv])

def play(args):
    p=argparse.ArgumentParser(description="Run the engine's interactive protocol console.")
    p.add_argument("--model");a=p.parse_args(args);c=read_settings();engine=path(c["engine"]);model=path(a.model or c["champion"])
    if not engine.is_file() or not model.is_file():raise RuntimeError("Engine or model missing. Run setup_engines.bat and train.bat.")
    env=os.environ.copy();env.update(JZ_PYTHON=str(require_venv()),JZ_WORKER=str(ROOT/"worker.py"),JZ_MODEL=str(model),JZ_DEVICE=c["device"])
    run([engine],env=env)

def tests(args):
    p=argparse.ArgumentParser(description="Run trainer tests, including actual engine if configured.");p.parse_args(args)
    c=read_settings();env=os.environ.copy()
    if path(c["engine"]).is_file():env["JZ_TEST_ENGINE"]=str(path(c["engine"]))
    if env.get("JZ_TEST_ENGINE") and path(c["champion"]).is_file():env["JZ_TEST_MODEL"]=str(path(c["champion"]))
    run([require_venv(),"-m","unittest","discover","-s","tests","-v"],env=env)

COMMANDS={"install":install,"configure":configure,"get_fsf":get_fsf,"build_engine":build_engine,"setup_engines":setup_engines,"doctor":doctor,"test":tests,"play":play}
STAGES=("teacher","reanalyse","train","selfplay","train_next","arena","gate","cycle")
def main():
    if len(sys.argv)<2:raise ValueError("Specify a launcher command.")
    cmd,*args=sys.argv[1:]
    if cmd in COMMANDS:COMMANDS[cmd](args)
    elif cmd in STAGES:launch(cmd,args)
    else:raise ValueError(f"Unknown launcher command: {cmd}")
if __name__=="__main__":
    try:main()
    except (OSError,ValueError,RuntimeError,subprocess.CalledProcessError,subprocess.TimeoutExpired) as e:
        print(f"ERROR: {e}",file=sys.stderr);sys.exit(1)
