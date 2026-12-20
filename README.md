# Janggi Zero trainer 0.1

Experimental, independent policy/WDL network and self-play learning system
for [Janggi-zero](https://github.com/gaong5247-cmd/Janggi-zero).

## Install
Python 3.11 recommended. Install the matching PyTorch CUDA wheel for your
OS/GPU from [PyTorch](https://pytorch.org/get-started/locally/) first,
then `python -m pip install -r requirements.txt`.
For a CPU-only experiment install the CPU PyTorch wheel instead.
Build the Rust engine separately, and get a Fairy-Stockfish LARGEBOARDS
binary that supports the `janggi` UCI variant. A janggi NNUE file can
be passed via `--evalfile`; without one the teacher uses its available
evaluation. The upstream teacher is a separate executable, not linked
into Rust. Use a verified compatible pyffish/FSF version.

## Windows quick start (.bat)

Open Command Prompt in this directory (or double-click individual scripts).
Recommended: Python 3.11/3.12 x64. Rust and Git are needed only if building the
engine from source; alternatively download the Windows artifact from the
Janggi-zero GitHub Actions run and point the config at its extracted executable.

```bat
install.bat
setup_engines.bat --download-fsf --build
doctor.bat
```

- `install.bat`: creates/reuses private `.venv`. Auto-selects CPU or CUDA 12.8
  from NVIDIA availability. Use `install.bat cpu`, `install.bat cu126`,
  or `install.bat cu128` to override. CUDA selection verifies a real GPU
  operation and does not silently fall back to CPU. Update GPU drivers or
  choose CPU if your GPU does not support the selected PyTorch wheel.
- `setup_engines.bat`: optional interactive engine setup.
  `get_fsf.bat` downloads only a compatible official largeboard release.
  If that asset is unavailable, manually download an appropriate binary
  from [FSF releases](https://github.com/fairy-stockfish/Fairy-Stockfish/releases).
  `build_engine.bat` builds/tests the sibling Janggi-zero repository, or
  clones it under `engines/` if missing. No updates to existing source checkout
  are performed automatically.
- `configure.bat`: set FSF, Janggi-zero, optional janggi NNUE file and device
  interactively. Defaults and settings are kept in ignored
  `config.local.json`, which can also be edited manually for tuning.
  Example: `configure.bat --fsf "C:\engines\fairy-stockfish.exe" --engine "C:\engines\janggi-zero.exe" --device cuda`.
- `doctor.bat`: checks imports, CUDA, VRAM, engine paths and FSF's janggi
  UCI handshake. `test.bat`: run unit/integration tests.
- `play.bat`: start engine protocol console with configured trained model.

### Training stages

| Batch | Action |
|---|---|
| `teacher.bat` | FSF MultiPV → data/teacher.jsonl |
| `gensfen_import.bat` | Native FSF BIN → JSONL ([guide](GENSFEN.md)) |
| `train.bat` | Initial model → runs/champion.pt |
| `arena.bat` | Champion vs FSF → runs/fsf-arena.json |
| `selfplay.bat` | Independent self-play → data/selfplay.jsonl |
| `train_next.bat` | Train candidate from champion + replay |
| `gate.bat` | Candidate vs champion; report only (no promotion) |
| `run_all.bat` | New timestamped experiment with automatic conditional promotion |

For a small first test:

```bat
teacher.bat --positions 1000 --nodes 1000
train.bat --batch 64 --epochs 2
arena.bat --pairs 2 --visits 32
selfplay.bat --games 8 --parallel 4 --visits 64
train_next.bat
gate.bat
```

### Live self-play spectator (Tkinter)

On Windows, the spectator opens automatically during each self-play stage
(not during teacher generation, training, or arena). Watch any active game
with live 9×10 board, palace diagonals, latest move highlights, side to move,
and completed-game/data counters. The four opening arrangements per side
are already sampled independently by the training pipeline.

```bat
selfplay.bat --watch
run_all.bat --no-watch
```

The viewer runs in a separate Python process with a bounded non-blocking
snapshot queue. Closing or pausing it does not pause training; fast moves
may skip visual frames rather than slow down search. The window closes when
that self-play stage ends. No additional pip dependency is required on a
standard Windows Python installation with Tcl/Tk. For a headless environment,
use `--no-watch`. The external hanja artwork is bundled offline; see
[artwork attribution and license](assets/janggi/ATTRIBUTION.md).

### Faster neural gates

Neural-vs-neural gates now batch 16 concurrent games by default, without
changing visits or the fixed paired-bootstrap promotion rule. The two
models take turns evaluating their own batch; only complete color-swapped
pairs are counted, in predetermined opening order. Finished games free
slots immediately even if an earlier pair has not finished. Progress
reports both completed games and ordered pairs, plus per-engine batch sizes.
FSF arenas retain their
sequential opponent path.

```bat
gate.bat --model runs/candidate.pt --opponent runs/champion.pt --visits 16 --pairs 24 --arena-parallel 32 --out runs/gate_fast.json
```

To avoid spending a full gate on every weak candidate, opt into a cheap
preliminary screen with independent openings:

```bat
gate.bat --model runs/candidate.pt --opponent runs/champion.pt --visits 16 --pairs 24 --arena-parallel 32 --screen-pairs 6 --screen-visits 8 --screen-min-score 0.55 --out runs/gate_screened.json
```

Only candidates passing the preliminary score threshold (and no capped
games) proceed to the full gate. Screen results are never used to promote
or pooled with full-budget results. A rejected screen saves compute but
can miss a genuinely stronger candidate; use the ordinary full gate to
recheck uncertain candidates. A passing screen adds overhead before the
full gate. Reports include the screen, whether the full gate ran, and
total elapsed time. Use the same flags for an automatic cycle.

For optional sequential evaluation, use `--sequential --pairs 48 --min-pairs 12`.
The mixture betting e-values use bounded paired scores and an evidence
threshold of 1/alpha (20 by default). This is an anytime-valid test under
independently sampled openings and the conditional mean null, not classical
SPRT. Early rejection can occur after min-pairs; promotion still needs at
least 20 pairs, no capped games, and the old paired bootstrap safeguard.
When the test reaches the maximum without sufficient evidence, it returns
inconclusive and preserves the Champion. There is no fixed-test fallback
after repeated peeking. The bootstrap lower bound is descriptive when
stopped sequentially. The reports include actual/requested pairs, early
stop, decision, elapsed seconds and e-values. The same options can be used
in the cycle with `--arena-parallel` and `--sequential-gate`. Actual speed
gains depend on GPU utilization and must be benchmarked.

### Quality-aware training experiments

The default legacy path still works. For selective FSF reanalysis of an
existing self-play dataset (one thread per local FSF worker):

```bat
reanalyse.bat --data data/selfplay.jsonl --positions 512 --workers 4 --threads 1 --nodes 2000 --out data/reanalysed.jsonl
train_next.bat --data data/teacher.jsonl data/reanalysed.jsonl --resume runs/champion.pt --teacher-fraction 0.3 --legacy-policy-weight 0.25 --distill-weight 0.2 --lr 0.0002 --epochs 2 --patience 1 --out runs/candidate_quality.pt
```

The reanalysis output replaces, rather than duplicates, the original rows.
Reanalysed rows count within the teacher fraction and are prioritised over
old teacher rows. Selection is a heuristic with game diversity and random
coverage; it is not a proven measure of tactical errors. Legacy positions
have only current FEN and last four moves, so history-dependent legal
mismatches are skipped and repetition context cannot be reconstructed.
New self-play rows preserve full history.

For future self-play, choose a small fraction of full-budget positions:

```bat
selfplay.bat --visits 4 --deep-visits 32 --deep-fraction 0.15 --cheap-policy-weight 0 --games 64 --parallel 64 --out data/quality_selfplay.jsonl
```

Cheap rows still train the outcome value head, but do not directly train
policy with a three-visit distribution. Full-budget rows train both heads.
Frozen-Champion KL distillation on self-play rows is opt-in, and increases
training compute. Validation reports weighted policy metrics and WDL;
best validation checkpoint is retained. Neither these settings nor the
heuristic guarantee Elo gains: use independent paired arenas at equal visits.
No change to Rust or to the network architecture is required.

### Expert continuation (read-only Champion)

`expert_next.bat --champion "C:/path/expertlow.pt" --teacher-data "runs/first/teacher.jsonl"`
runs one complete candidate experiment using the configured Rust and FSF
executables. The default is 128 games (32 concurrent), all 16 initial
formations cycled evenly, 40 stochastic opening plies, 8 visits with 15%
of positions sampled at 32 visits, and up to 4096 unique FSF reanalysis
targets using one engine thread per available logical CPU. Defaults are
adjustable; a random recorded seed is used unless `--seed` is specified.

Training combines the reanalysed dataset with the original teacher data
at a target 30% teacher fraction (subject to available samples), learning
rate 0.0001, batch 64, up to three epochs with early stopping and frozen
Champion distillation. It saves the lowest finite validation loss checkpoint.
The screening gate uses 12 games at 8 visits; qualified candidates then
play 48 independent games at 16 visits. No automatic promotion is performed,
even if the gate passes. All results are stored in a fresh
`runs/expert_next_<timestamp>/` folder. Use `--replay` for distinct older
self-play datasets, never supplying both raw and reanalysed versions of
the same games. Use `--watch` to spectate, or `--help` for all options.
Actual reanalysis coverage depends on compatible legal positions and FSF
results. More games and reanalysis require more time; no gain is guaranteed.

### Fast local learning experiments

For a short experimental generation, start with 32 games, 16 concurrent
games, 16 visits and one training epoch. Increase parallel games only if
memory and throughput measurements justify it. Fewer visits reduce search
quality, so stronger final training and arena budgets should be tested
separately. The evaluator now caches up to 8192 exact position histories
(without root noise); set environment variable `JZ_EVAL_CACHE=0` to disable
persistent caching for comparison. Training aggregates GPU metrics on-device
until each epoch ends. Self-play prints actual plies/sec and pending rows.
No Rust rebuild is needed for these changes.

### Parallel CPU teacher data generation

Automatic logical-CPU budgeting is now the default. Each worker owns a
persistent FSF executable and private rule state, playing independent games.
The default is one FSF search thread per worker with 32 MiB hash per worker
for BAT/cycle runs. The parent alone creates atomic dataset checkpoints and
reports positions per second. CPU utilization varies with search, process
startup and checkpoint I/O; changing worker count changes game completion
order. For machines with unusual CPU affinity/group layouts, specify a budget.

```bat
teacher.bat --workers 0 --threads 1 --positions 20000
run_all.bat --teacher-workers 0 --teacher-threads 1
```

Set `--workers 8` (cycle: `--teacher-workers 8`) to use fewer processes.
`--teacher-hash-mb` sets the hash per worker for the cycle; with many workers
reduce it if RAM usage is high. The separate arena thread setting remains
`--threads` on run_all.bat. Windows limits the pool to 61 processes.
GPU training and neural self-play still use the existing batch settings.

### Restarting an interrupted teacher run

Teacher data are now saved atomically after each productive game and on
interruption. Temporary Windows sharing violations are retried with bounded
backoff, preserving the last readable JSONL and a complete .tmp snapshot if
the destination stays locked. Close editors or preview panes viewing the
dataset before resuming; validated pending snapshots are recovered automatically. A game with no exact PV is skipped; missing PVs are retried
with higher node budget and MultiPV 1. After 12 consecutive empty games
(the default), generation stops with diagnostics instead of looping forever.
The original rules mismatch checks remain strict.

Continue a manual teacher dataset to a total target:
```bat
teacher.bat --positions 20000 --resume-data
```
Continue an automated run interrupted **before the initial model is saved**:
```bat
run_all.bat --run "runs/20261217-201955-890769" --resume-teacher
```
If an older version never saved its teacher file, generation starts from
zero in that same run directory. This is not a post-training cycle resume.

For the completely automatic loop: `run_all.bat`. All CLI options can be
appended to the stage BATs, for example `run_all.bat --parallel 8 --generations 3`.
Stage outputs are protected from accidental replacement; set a different
`--out` or explicitly use `--overwrite` when appropriate. The automated
loop creates a separate run directory and does not replace the manual
champion. Configure the champion path in `config.local.json` to use a model
from a completed run. GPU training time and driver compatibility depend on
your PC; the CPU-only Windows CI is a smoke test, not a CUDA benchmark.

## Start the whole experiment (Windows example)
```powershell
python run_cycle.py --engine ../Janggi-zero/target/release/janggi-zero.exe --fsf C:/engines/fairy-stockfish.exe --run runs/first --teacher-positions 20000 --teacher-nodes 2000 --generations 5 --visits 128 --selfplay-games 64 --parallel 16 --batch 128 --device cuda
```
On Linux omit the .exe extension. Use a new run directory each time;
existing run directories are not overwritten. For a GTX 1660 SUPER,
start with 16 simultaneous games and 128 visits, batch 128; measure VRAM
and speed before increasing them. Training and neural inference (including
self-play and arena) default to FP32. For an optional CUDA FP16 autocast
comparison, set `$env:JZ_PRECISION = "fp16"` in PowerShell before launching.
Set `$env:JZ_PRECISION = "fp32"` or remove the variable to restore FP32.
CPU always uses FP32. Compare throughput on the same model, batch, openings
and visits; watch VRAM use because FP32 can consume more memory.

## Individual stages
```sh
python pipeline.py teacher --fsf /path/to/fairy-stockfish --positions 20000 --nodes 2000 --multipv 8 --out data/teacher.jsonl
python pipeline.py train --data data/teacher.jsonl --out runs/g0.pt --epochs 3
python pipeline.py arena --engine ../Janggi-zero/target/release/janggi-zero --model runs/g0.pt --fsf /path/to/fairy-stockfish --pairs 20 --out runs/teacher-arena.json
python pipeline.py selfplay --engine ../Janggi-zero/target/release/janggi-zero --model runs/g0.pt --games 64 --parallel 16 --visits 128 --out data/g1.jsonl
python pipeline.py train --data data/teacher.jsonl data/g1.jsonl --resume runs/g0.pt --teacher-fraction 0.30 --out runs/g1.pt
python pipeline.py arena --engine ../Janggi-zero/target/release/janggi-zero --model runs/g1.pt --opponent runs/g0.pt --pairs 20 --out runs/gate.json
```

## Research design
- Rules: FSF `janggi` with 16 randomized legal starting arrangements; the
  optional game-end claims returned by pyffish are always taken. Full game
  history is preserved for rules, last four moves are in network input.
- Teacher: UCI MultiPV scores (exact, not bound-only) become a soft policy,
  and a heuristic CP-to-WDL target. Sampling alternate teacher moves
  broadens initial coverage. No source patch is needed for this data export.
- Network: 24-plane 9×10 input, 6 residual blocks × 96 channels by default,
  learned from/to policy logits over 8,100 actions, legal-mask cross-entropy,
  and WDL value head. Checkpoint selected by held-out game-group validation.
- Self-play: independent PUCT search in Rust, root Dirichlet noise, early
  visit-count sampling, later argmax, true terminal WDL supervision.
  Games hitting the ply cap without a rule result are discarded rather than
  fabricated as draws.
- Arena: paired identical randomized opening, swapped colors. Reports W/D/L,
  score and exploratory one-sided paired bootstrap lower bound. Candidate
  promotion requires ≥20 pairs, lower bound >50%, no capped games.
  A ply-capped arena game counts as a draw and is separately reported; the
  gate cannot promote with any capped games. This is not a formal SPRT.
- Cycle: initial supervised model → benchmark versus FSF → new self-play
  data → warm start candidate → paired arena against champion → conditional
  promotion → repeat. Teacher training mix targets 30%, 15%, 5%, then zero.
  The latest four self-play generations are replayed. Later FSF match tests
  are monitoring only, never feeding back FSF evaluations.
- Outputs: JSONL positions, .pt checkpoints, JSON arena reports. Use only
  trusted checkpoints; loading uses PyTorch weights-only mode.

## Status / limitations
Initial CPU smoke tests in GitHub Actions build Rust and upstream FSF and use
small teacher data and a reduced CNN. No performance/Elo claim, CUDA benchmark,
trained release weight, native Rust move generator, transformer, tactical
solver or distributed volunteer training yet. CUDA training runs locally or
on your own GPU runner, not the normal hosted CPU runner. Full GUI protocol
conformance and large-scale game-rule/perft validation remain to be done.
For long self-play the Python rules bridge is a likely bottleneck; profile
before porting it. Training currently reloads the network weights, not optimizer
state; JSONL dataset loading is intended for early experiments, not billions
of positions.

GPL-3.0-or-later. Thanks to Fairy-Stockfish and pyffish (GPL rules/teacher),
AlphaZero and LCZero (research inspiration). We do not redistribute modified
FSF sources or proprietary networks. Check third-party network/data license
terms before publishing generated or imported artifacts.

### Rust/Python IPC speedup

Rebuild the companion Rust engine to use buffered typed JSON frames and a
bounded exact-history cache on the Rust side. The Python worker also gathers
only legal policy logits before copying them to CPU (instead of all 8,100
actions), without changing the legal-action softmax or model architecture.
Both sides remain compatible with the original JSON protocol. Root noise is
never cached in Rust. Cache entries belong to one immutable worker/model.

PowerShell settings:
```powershell
$env:JZ_IPC_PROFILE = "1"
$env:JZ_RUST_EVAL_CACHE = "4096"
$env:JZ_FULL_LOGITS = "0"
```
The profiler reports avoided evaluations, pipe requests/bytes, JSON
encode/decode time and worker wait time (the latter includes neural/rules
compute). Set the cache to 0 and full logits to 1 for an A/B comparison.
`benchmark_ipc.py --engine PATH --model PATH --device cuda` replays the same
root positions and visits with both configurations; optionally supply
`--baseline-engine PATH_TO_OLD_EXE` to include the original Rust transport.
Scores and move agreement can differ slightly due to floating-point batching.
No particular end-to-end speedup is guaranteed.

### Adaptive teacher-to-self-play curriculum (separate experiment)

Start from an existing read-only Champion, for example `expertlow.pt`:

```powershell
.\curriculum.bat --run runs/curriculum_001 --champion "C:/path/expertlow.pt" --teacher-data "runs/first/teacher.jsonl" --replay "runs/expert_v4/reanalysed.jsonl" --start-teacher 0.85 --generations 100
```

The nominal linear schedule starts at 85% FSF-labelled rows and aims for
0% after 100 generations. It **only lowers the ratio on a successful full
paired gate**, by at most two percentage points at a time. Three consecutive
non-promotions raise the ratio by three points (capped at 90%). A screen
rejection is inconclusive, not evidence of regression. It never promotes
directly from a screen. All parameters are adjustable, including
`--start-teacher` (e.g. 0.80 or 0.90 after a controlled ratio experiment).

Each generation generates balanced self-play and selectively reanalyses new
games. The FSF reanalysis limit decreases with the ratio and is capped at
half the new rows. The rolling replay contains the last eight generations;
at zero teacher fraction raw self-play is used and FSF reanalysis is skipped.
Search visits rise from 16 to 32 as teacher dependence decreases. The model
architecture is preserved; training defaults to 18,007 train rows maximum,
2,000 validation rows maximum, batch 128, learning rate 0.0001, maximum four
epochs and best validation checkpoint selection. The strict mixture samples
both pools without replacement to stay close to the requested fraction
(rounding to whole rows); if one pool is scarce the total sample count drops.
Reanalysed rows count as teacher, with a target 55% share of teacher rows when
available. Actual train/validation counts are logged separately. The previous
training defaults and expert_next command are unchanged.

New outputs live in the named run folder; original Champion and data are
read-only. Every completed stage is published atomically and reused on resume.
An interrupted stage restarts (unfinished temporary outputs are retained).
The original teacher/replay files are SHA-256 checked on resume. The
`state.json` file contains every gate decision, actual ratio and current
Champion path; `champion.pt` is the latest accepted copy. Never run two
processes on the same folder.

```powershell
.\curriculum.bat --run runs/curriculum_001 --resume
# Extend an existing run; the nominal target generation stays unchanged:
.\curriculum.bat --run runs/curriculum_001 --resume --generations 150
```

If abruptly terminated while the run lock remains, remove its
`curriculum.lock` only after confirming the previous process is no longer
running. A run may reach generation 100 without reaching zero teacher
fraction; the schedule is gated by actual results, not a guarantee of Elo
improvement. Use `--help` to configure compute budgets and adaptation.
