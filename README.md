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

## Start the whole experiment (Windows example)
```powershell
python run_cycle.py --engine ../Janggi-zero/target/release/janggi-zero.exe --fsf C:/engines/fairy-stockfish.exe --run runs/first --teacher-positions 20000 --teacher-nodes 2000 --generations 5 --visits 128 --selfplay-games 64 --parallel 16 --batch 128 --device cuda
```
On Linux omit the .exe extension. Use a new run directory each time;
existing run directories are not overwritten. For a GTX 1660 SUPER,
start with 16 simultaneous games and 128 visits, batch 128; measure VRAM
and speed before increasing them. CUDA autocast can work without Tensor Cores
but throughput depends on device/operations.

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
