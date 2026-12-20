# Fairy-Stockfish native training data (Janggi)

This importer is for **variant-nnue-tools** (the Fairy-Stockfish training
data generator), not the official chess Stockfish BIN/BINPACK, and not
arbitrary older gensfen forks. Confirm the executable/version used to
generate your data. The modern command is `generate_training_data`; some
older builds use `gensfen` and a different encoding.

## 1. Generate a small test first

Get a LARGEBOARDS build of
[variant-nnue-tools](https://github.com/fairy-stockfish/variant-nnue-tools/releases)
and run it from the trainer directory. Create `data` first if needed.
For example, type these commands in the generator:

```
uci
setoption name UCI_Variant value janggi
setoption name Threads value 6
setoption name Hash value 256
setoption name Use NNUE value false
isready
generate_training_data depth 5 nodes 2000 count 100000 random_move_count 8 random_move_max_ply 24 random_multi_pv 4 write_min_ply 5 book gensfen_openings.epd seed jz001 set_recommended_uci_options data_format bin output_file_name data/gensfen_001
quit
```

This is a starting configuration, not an experimentally optimal search budget.
The 260422 LB release rejects `filter_captures`; leave it out on that build.
Some newer source versions support `filter_captures 0` to retain capture targets.
If you have a matching Janggi NNUE, set `EvalFile` to its path and the
generator's `Use NNUE` option appropriately (e.g. `pure` when advertised).
The supplied EPD book covers all 16 top/bottom horse-elephant formations.
Native generation avoids launching a new Python UCI search for every position.
The normal engine executable used by teacher.bat may not have this command.
Wait until generation ends before importing. Use a new output filename for
each run: the generator can append to existing BINs.

## 2. Import and verify

With the trainer's installed virtual environment, PowerShell:

```powershell
.\gensfen_import.bat --input data/gensfen_001.bin --out data/gensfen_001.jsonl --verify-with engines/variant-nnue-tools.exe
```

Replace the executable path with the **same** version used to generate the
BIN. This runs its native `convert_plain` on a temporary sample and requires
agreement with the Python decoder before processing. Use `--verify-samples 512`
for a larger check. Without an executable, omit the verification option; this
does not establish compatibility with an unknown build. After successful
verification, subsequent shards of the same build can be imported directly.

- Default: 64-byte packed board + 8-byte metadata = 72 bytes per record.
- If compiled with `largedata=yes`, specify `--packed-bits 1024` (136 bytes).
  Do not guess based only on file size, since it can be divisible by both.
- Multiple same-layout BINs: `--input data/a.bin data/b.bin`.
- `--limit 100000` stops at the first 100,000 accepted records.
- Corrupt or mismatched records abort by default. `--skip-invalid` logs the
  first ten failures and counts them; only use after confirming the format.
- The converter streams records and atomically publishes a new JSONL. It
  never changes the input BIN or overwrites existing output by default.
  `--overwrite` is explicit. Terminal FENs are excluded.

For a legacy generator which has its own `convert_plain` command, use the
matching generator to produce text (the exact command syntax may differ).
Modern variant-nnue-tools syntax is:

```
setoption name UCI_Variant value janggi
convert_plain targetfile data/gensfen_001.bin output_file_name data/gensfen_001.txt
quit
```

Then use `--plain --input data/gensfen_001.txt --out data/gensfen_001.jsonl`.
The recognized plain record is five labeled lines (`fen`, `move`, `score`,
`ply`, `result`) followed by `e`. Score calibration assumes current
variant-nnue-tools internal score units; older converters may differ.
If legacy BIN or text fails, supply its original executable version and
a sample; do not use a forced 72-byte layout.

## 3. Train

All imported rows use `source: fsf` and `target_source: fsf_gensfen`.
They count as existing teacher data for the curriculum without changes to
the engine or neural network. For an existing curriculum, start a new
run rather than altering its recorded inputs or overwriting a Champion:

```powershell
.\curriculum.bat --run runs/curriculum_gensfen_001 --champion "PATH/TO/expertlow.pt" --teacher-data "runs/20261217-201955-890769/teacher.jsonl" data/gensfen_001.jsonl --replay "runs/expert_v4/reanalysed.jsonl" --start-teacher 0.85 --generations 100
```

The parser streams with bounded memory, but the current training pipeline
loads JSONL rows into memory before sampling. Start with 100k–200k positions;
very large datasets need sharding/sampling or a streaming trainer before use.

## Label semantics and limitations

The packed board traverses ranks 10–1, files a–i, with compact 9-wide king
square indices. The PV move uses a different native 12-wide square encoding
with 7 bits per square. The remaining metadata includes a signed 16-bit
internal evaluation, unsigned 16-bit native move and ply, signed 8-bit
side-to-move game result and one padding byte. Score conversion follows
the inspected upstream `UCI::value` function (100 / 208). WDL mixes the
trainer's heuristic score calibration (75%) and side-to-move final game result
(25%, configurable via `--result-weight`). The saved raw score/result/ply
remain available for future target calibration.

Unlike our MultiPV records, BIN stores just the first PV move. Policy is a
one-hot target, not a fabricated probability distribution. There is no
complete game history or game identifier. History planes are zeroed; the
validation split group is a stable hash of board + side to move. Exact
positions in imported data share a group, but related positions or duplicate
positions in other datasets may cross the split. Use independent arena
evaluation as the strength test. Add MultiPV reanalysis or independent
self-play to cover tactical/checked positions and richer policy labels.

## Sources

- [Official training data generation guide](https://github.com/fairy-stockfish/variant-nnue-pytorch/wiki/Training-data-generation)
- [Technical details](https://github.com/fairy-stockfish/variant-nnue-pytorch/wiki/Technical-details)
- [PackedSfenValue](https://github.com/fairy-stockfish/variant-nnue-tools/blob/tools/src/tools/packed_sfen.h)
- [Packing code](https://github.com/fairy-stockfish/variant-nnue-tools/blob/tools/src/tools/sfen_packer.cpp)
- [Native types](https://github.com/fairy-stockfish/variant-nnue-tools/blob/tools/src/types.h)
- [Janggi piece indexing](https://github.com/fairy-stockfish/variant-nnue-tools/blob/tools/src/variant.cpp)
- [Teacher generation/results](https://github.com/fairy-stockfish/variant-nnue-tools/blob/tools/src/tools/training_data_generator.cpp)
- [Plain converter](https://github.com/fairy-stockfish/variant-nnue-tools/blob/tools/src/tools/convert.cpp)

The fixture tests check the field layout, signed labels, both record sizes,
pass-move encoding, malformed records and JSONL semantics. First-run
`--verify-with` is recommended because the fixture is constructed from
the source specification, not captured from an actual executable.
