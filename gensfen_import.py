# SPDX-License-Identifier: GPL-3.0-or-later
"""Import Fairy-Stockfish variant-nnue-tools PackedSfenValue data (Janggi)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import time
from dataclasses import dataclass

from common import index, result_wdl, wdl, replace_with_retry

# Upstream variant-nnue-tools: src/tools/{packed_sfen.h,sfen_packer.cpp},
# src/{types.h,variant.cpp,uci.cpp}. The compressed board uses 9-wide
# squares, but the stored Move is a truncated native 12-wide Move!
PIECE_ORDER = "RCPNBAK"  # ascending PieceType, royal king last
TAIL = struct.Struct("<hHHbB")  # score, move, gamePly, result, padding
RECORD_SIZES = {512: 72, 1024: 136}
MAX_COUNTS = dict(R=2, C=2, P=5, N=2, B=2, A=2, K=1)
PAWN_VALUE_EG = 208  # upstream UCI::value scales internal units by 100/208


@dataclass(frozen=True)
class PositionRecord:
    fen: str
    move: str
    raw_score: int
    ply: int
    result: int


class Bits:
    def __init__(self, data: bytes):
        self.bits = int.from_bytes(data, "little")
        self.remaining = len(data) * 8

    def read(self, n):
        if self.remaining < n:
            raise ValueError("packed board exceeds record")
        val = self.bits & ((1 << n) - 1)
        self.bits >>= n
        self.remaining -= n
        return val


def native_square(s):
    rank, file = divmod(s, 12)
    if rank >= 10 or file >= 9:
        raise ValueError(f"native square outside Janggi: {s}")
    return chr(97 + file) + str(rank + 1)


def decode_move(raw, board, turn):
    src, dst = (raw >> 7) & 127, raw & 127
    move = native_square(src) + native_square(dst)
    kind = raw >> 14
    if raw in (0, 129):
        raise ValueError("record has no PV move")
    # SPECIAL (7 << 14) becomes 3 << 14 in uint16_t. Janggi has
    # no promotions, drops or castling. Accept only a same-square king pass.
    p = board[(src // 12) * 9 + src % 12]
    if not p or p.isupper() != (turn == "w"):
        raise ValueError("PV origin is not a side-to-move piece")
    if src == dst:
        if kind != 3 or p.upper() != "K":
            raise ValueError("invalid pass move")
    elif kind != 0:
        raise ValueError("unsupported native move type")
    return move


def fen_board(board, turn, halfmove, fullmove):
    ranks = []
    for rank in range(9, -1, -1):
        run = 0
        parts = []
        for p in board[rank * 9:rank * 9 + 9]:
            if not p:
                run += 1
                continue
            if run:
                parts.append(str(run))
                run = 0
            parts.append(p)
        if run:
            parts.append(str(run))
        ranks.append("".join(parts))
    return "/".join(ranks) + f" {turn} - - {halfmove} {max(1, fullmove)}"


def validate_board(board):
    for upper in (True, False):
        for p, limit in MAX_COUNTS.items():
            c = p if upper else p.lower()
            count = board.count(c)
            if count > limit or (p == "K" and count != 1):
                raise ValueError(f"invalid Janggi piece count: {c}={count}")
        for p in ("K", "A"):
            c = p if upper else p.lower()
            for s, piece in enumerate(board):
                if piece == c and not (3 <= s % 9 <= 5 and
                    (0 <= s // 9 <= 2 if upper else 7 <= s // 9 <= 9)):
                    raise ValueError(f"{c} outside palace")


def decode_record(data, size_bits=512):
    """Decode the documented current variant-nnue-tools format, not chess BIN."""
    if size_bits not in RECORD_SIZES or len(data) != RECORD_SIZES[size_bits]:
        raise ValueError("wrong PackedSfenValue size")
    pos_bytes = size_bits // 8
    raw_score, raw_move, ply, result, _padding = TAIL.unpack_from(data, pos_bytes)
    if not -32000 <= raw_score <= 32000 or result not in (-1, 0, 1):
        raise ValueError("invalid score/result (possibly wrong layout)")
    b = Bits(data[:pos_bytes])
    turn = "b" if b.read(1) else "w"
    wk, bk = b.read(7), b.read(7)
    if wk >= 90 or bk >= 90 or wk == bk:
        raise ValueError("invalid packed king square")
    board = [""] * 90
    board[wk], board[bk] = "K", "k"
    for rank in range(9, -1, -1):
        for file in range(9):
            s = rank * 9 + file
            if s in (wk, bk):
                continue
            if not b.read(1):
                continue
            # Odd 5-bit Huffman code: the first bit was already consumed.
            pt = b.read(4)
            if pt >= 6:
                raise ValueError("unexpected non-king piece index")
            p = PIECE_ORDER[pt]
            board[s] = p.lower() if b.read(1) else p
    # Upstream stores counts for every piece type, including kings,
    # even for variants with no piece drops. Janggi requires all zero.
    if b.read(14 * (7 if size_bits == 1024 else 5)):
        raise ValueError("unexpected pieces in hand")
    if b.read(4) or b.read(1):
        raise ValueError("Janggi cannot have castling/en-passant rights")
    halfmove = b.read(6)
    fullmove = b.read(8) | (b.read(8) << 8)
    halfmove |= b.read(1) << 6
    if b.bits:
        raise ValueError("nonzero unused packed bits (wrong layout?)")
    validate_board(board)
    return PositionRecord(fen_board(board, turn, halfmove, fullmove),
                          decode_move(raw_move, board, turn), raw_score, ply, result)


def binary_records(path, size_bits):
    size = RECORD_SIZES[size_bits]
    length = path.stat().st_size
    if not length or length % size:
        raise ValueError(f"{path}: {length} bytes is not a nonempty multiple of {size}; "
                         "use the matching generator layout; finish generation first")
    with path.open("rb") as f:
        for n in range(length // size):
            raw = f.read(size)
            if len(raw) != size:
                raise ValueError(f"{path}: file changed during import")
            yield n + 1, raw
        if f.read(1):
            raise ValueError(f"{path}: file grew during import")


def plain_records(path):
    """Official convert_plain records: fen/move/score/ply/result/e."""
    fields = {}
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line == "e":
                if set(fields) != {"fen", "move", "score", "ply", "result"}:
                    raise ValueError(f"{path}: incomplete plain record")
                rec = PositionRecord(fields["fen"], fields["move"], int(fields["score"]),
                                     int(fields["ply"]), int(fields["result"]))
                if not -32000 <= rec.raw_score <= 32000 or rec.result not in (-1, 0, 1) or not 0 <= rec.ply <= 65535:
                    raise ValueError(f"{path}: invalid plain score, result or ply")
                yield rec
                fields = {}
            else:
                key, sep, value = line.partition(" ")
                if not sep or key not in {"fen", "move", "score", "ply", "result"} or key in fields:
                    raise ValueError(f"{path}: unexpected plain field: {key}")
                fields[key] = value.strip()
    if fields:
        raise ValueError(f"{path}: unfinished plain record")


def score_cp(raw):
    # C++ signed integer division truncates toward zero.
    return math.trunc(raw * 100 / PAWN_VALUE_EG)


def validate_fen(fen):
    # Validate standalone/plain input before passing it to the native rules library.
    fields = fen.split()
    if len(fields) != 6 or fields[1] not in ("w", "b") or fields[2:4] != ["-", "-"]:
        raise ValueError("not a standard Janggi FEN")
    ranks = fields[0].split("/")
    if len(ranks) != 10:
        raise ValueError("invalid rank count")
    board = []
    for rank in reversed(ranks):
        squares = []
        for c in rank:
            if c in "123456789":
                squares.extend([""] * int(c))
            elif c in "RCPNBAKrcpnbak":
                squares.append(c)
            else:
                raise ValueError("invalid piece character")
        if len(squares) != 9:
            raise ValueError("invalid rank width")
        board.extend(squares)
    if not 0 <= int(fields[4]) <= 65535 or not 1 <= int(fields[5]) <= 65535:
        raise ValueError("invalid FEN move counters")
    validate_board(board)


def to_row(rec, inspect, result_weight):
    # No prior moves or game IDs are stored. Don't fabricate history.
    current, legal_moves, terminal = inspect(rec.fen, [])
    if terminal is not None or not legal_moves:
        return None
    # Alias normalization is handled by rules.inspect/pyffish.
    legal = sorted(set(map(index, legal_moves)))
    move = index(rec.move)
    if move not in legal:
        raise ValueError(f"stored PV {rec.move} illegal in {current}")
    cp = score_cp(rec.raw_score)
    # Explicitly heuristic score calibration, not an estimated WDL model.
    evaluation = wdl(rec.raw_score, True) if abs(rec.raw_score) >= 31754 else wdl(cp)
    actual = result_wdl(rec.result)
    target = [(1 - result_weight) * x + result_weight * y for x, y in zip(evaluation, actual)]
    # Same position/side gets the same split group even across BIN shards.
    # This prevents exact position repeats crossing the split within imports,
    # but adjacent positions in the original game may still cross it.
    key = " ".join(current.split()[:2])
    group = "gensfen:" + hashlib.blake2b(key.encode(), digest_size=16).hexdigest()
    return dict(format=1, variant="janggi", game=group, fen=current, history=[],
                legal=legal, policy=[[move, 1.0]], wdl=target, source="fsf",
                target_source="fsf_gensfen", gensfen_score_raw=rec.raw_score,
                gensfen_score_cp=cp, gensfen_ply=rec.ply, gensfen_result=rec.result)


def verify_with_generator(exe, path, bits, samples):
    """Check actual decoder output against the matching generator's convert_plain."""
    size = RECORD_SIZES[bits]
    with tempfile.TemporaryDirectory(prefix="jz-gensfen-") as tmp:
        root = Path(tmp)
        with path.open("rb") as f:
            data = f.read(size * samples)
        if not data or len(data) % size:
            raise ValueError("verification input is empty or truncated")
        (root / "sample.bin").write_bytes(data)
        command = ("uci\nsetoption name UCI_Variant value janggi\n"
                   "setoption name Use NNUE value false\nisready\n"
                   "convert_plain targetfile sample.bin output_file_name sample.txt\nquit\n")
        proc = subprocess.run([str(exe.resolve())], input=command, text=True, encoding="utf-8",
                              errors="replace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              cwd=root, timeout=180, check=True)
        output = root / "sample.txt"
        if not output.exists():
            raise RuntimeError("matching generator must support convert_plain; output:\n" + proc.stdout[-2500:])
        official = list(plain_records(output))
        if len(official) != len(data) // size:
            raise ValueError("official converter returned unexpected record count")
        for i, ref in enumerate(official):
            got = decode_record(data[i * size:(i + 1) * size], bits)
            if got != ref:
                raise ValueError(f"official decoder disagrees at record {i+1}:\nours={got}\nofficial={ref}")
        print(f"official convert_plain verified {len(official)} records: {path}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", nargs="+", type=Path, required=True, help="BIN shards, or plain files with --plain")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--packed-bits", type=int, choices=RECORD_SIZES, default=512)
    p.add_argument("--plain", action="store_true", help="read official convert_plain text instead of BIN")
    p.add_argument("--verify-with", type=Path, help="matching variant-nnue-tools executable (recommended first import)")
    p.add_argument("--verify-samples", type=int, default=128)
    p.add_argument("--limit", type=int, default=0, help="stop after N accepted rows; 0 = all")
    p.add_argument("--result-weight", type=float, default=.25, help="WDL weight of game result, remaining weight from score")
    p.add_argument("--skip-invalid", action="store_true", help="skip/log invalid records instead of aborting")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    if not 0 <= a.result_weight <= 1 or a.limit < 0 or a.verify_samples < 1:
        p.error("invalid result weight, limit or verification sample count")
    if a.plain and a.verify_with:
        p.error("--verify-with checks binary input only")
    if a.out.exists() and not a.overwrite:
        p.error("output exists; use a new path or --overwrite")
    if a.out.resolve() in {x.resolve() for x in a.input}:
        p.error("output must differ from inputs")
    for path in a.input:
        if not path.is_file():
            p.error(f"input not found: {path}")
        if not a.plain and (not path.stat().st_size or path.stat().st_size % RECORD_SIZES[a.packed_bits]):
            p.error(f"{path}: not a nonempty multiple of {RECORD_SIZES[a.packed_bits]} bytes; check format")
    if a.verify_with:
        for path in a.input:
            verify_with_generator(a.verify_with, path, a.packed_bits, a.verify_samples)
    from rules import inspect
    a.out.parent.mkdir(parents=True, exist_ok=True)
    accepted = invalid = terminal = processed = 0
    started = time.monotonic()
    fd, temp = tempfile.mkstemp(prefix=a.out.name + ".", suffix=".staging", dir=a.out.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            for path in a.input:
                stream = (enumerate(plain_records(path), 1) if a.plain else
                          binary_records(path, a.packed_bits))
                for n, record in stream:
                    processed += 1
                    try:
                        rec = record if a.plain else decode_record(record, a.packed_bits)
                        if a.plain:
                            validate_fen(rec.fen)
                        row = to_row(rec, inspect, a.result_weight)
                        if row is None:
                            terminal += 1
                            continue
                    except (ValueError, RuntimeError) as e:
                        if not a.skip_invalid:
                            raise ValueError(f"{path}: record {n}: {e}") from e
                        invalid += 1
                        if invalid <= 10:
                            print(f"SKIP {path}:{n} {e}", flush=True)
                        continue
                    out.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
                    accepted += 1
                    if accepted % 10000 == 0:
                        print(f"gensfen rows={accepted} invalid={invalid} terminal={terminal} "
                              f"speed={accepted/max(.001,time.monotonic()-started):.1f} pos/s", flush=True)
                    if a.limit and accepted >= a.limit:
                        break
                if a.limit and accepted >= a.limit:
                    break
            if not accepted:
                raise ValueError("no usable positions; output not replaced")
            out.flush()
            os.fsync(out.fileno())
        if a.out.exists() and not a.overwrite:
            raise FileExistsError(a.out)
    except BaseException:
        Path(temp).unlink(missing_ok=True)
        raise
    replace_with_retry(temp, a.out)
    print(f"saved {accepted} FSF rows (read={processed}, invalid={invalid}, terminal={terminal}) to {a.out}",
          flush=True)


if __name__ == "__main__":
    main()
