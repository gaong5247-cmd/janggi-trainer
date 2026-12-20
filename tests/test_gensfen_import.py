import importlib.util
import tempfile
import unittest
from pathlib import Path
from dataclasses import replace
from common import START, index
from adaptive import teacher_target
from gensfen_import import (PositionRecord, decode_record, binary_records,
                            plain_records, score_cp, to_row, validate_fen)

# Independently assembled byte fixture from the upstream field layout.
# Not produced by a Fairy-Stockfish executable.
GOLDEN = bytes.fromhex("1accf04c576b7a860046302a954aa512008042a150280c6000101cc962498e00000000000000000000064b400000000000000000000000000000000000000000a0019a0057000100")
GOLDEN_LARGE = bytes.fromhex("1accf04c576b7a860046302a954aa512008042a150280c6000101cc962498e0000000000000000000000000060b004040000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000a0019a0057000100")


class GensfenTests(unittest.TestCase):
    def test_golden_native_move_and_board(self):
        r = decode_record(GOLDEN)
        self.assertEqual(r, PositionRecord(START.rsplit(" ", 2)[0] + " 70 300",
                                          "b1c3", 416, 87, 1))
        self.assertEqual(score_cp(r.raw_score), 200)
        self.assertEqual(score_cp(-209), -100)

    def test_large_layout(self):
        self.assertEqual(len(GOLDEN_LARGE), 136)
        self.assertEqual(decode_record(GOLDEN_LARGE, 1024), decode_record(GOLDEN))

    def test_turn_outcome_and_pass(self):
        b = bytearray(GOLDEN)
        b[0] |= 1  # black to move
        b[64:66] = (-416).to_bytes(2, "little", signed=True)
        b[66:68] = ((109 << 7) | 86).to_bytes(2, "little")  # b10c8
        b[70] = 255
        r = decode_record(b)
        self.assertEqual(r.fen.split()[1], "b")
        self.assertEqual((r.move, r.raw_score, r.result), ("b10c8", -416, -1))
        # Native SPECIAL is truncated from 7<<14 to 3<<14.
        b[66:68] = ((3 << 14) | (100 << 7) | 100).to_bytes(2, "little")  # e9e9
        self.assertEqual(decode_record(b).move, "e9e9")

    def test_reject_wrong_layout_corrupt_record(self):
        self.assertRaises(ValueError, decode_record, GOLDEN[:-1])
        b = bytearray(GOLDEN)
        b[70] = 2
        self.assertRaises(ValueError, decode_record, b)
        b = bytearray(GOLDEN)
        b[63] = 128
        self.assertRaises(ValueError, decode_record, b)
        b = bytearray(GOLDEN)
        b[66:68] = (0).to_bytes(2,"little")
        self.assertRaises(ValueError, decode_record, b)

    def test_output_row_and_grouping(self):
        def inspect(fen, moves):
            self.assertEqual(moves, [])
            return fen, ["b1c3","b1d3"], None
        rec = decode_record(GOLDEN)
        row = to_row(rec, inspect, .25)
        self.assertTrue(teacher_target(row))
        self.assertEqual(row["history"], [])
        self.assertEqual(row["policy"], [[index("b1c3"), 1.0]])
        self.assertAlmostEqual(sum(row["wdl"]), 1.)
        self.assertGreater(row["wdl"][0], row["wdl"][2])
        self.assertEqual(row["game"], to_row(replace(rec, fen=START), inspect, 0)["game"])
        self.assertRaises(ValueError, to_row, replace(rec, move="a1a2"), inspect, .25)
        self.assertIsNone(to_row(rec, lambda f,m: (f,[],1), .25))

    def test_stream_and_plain(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"sample.bin"
            path.write_bytes(GOLDEN * 2)
            self.assertEqual(list(binary_records(path,512)), [(1,GOLDEN),(2,GOLDEN)])
            path.write_bytes(GOLDEN+b"x")
            self.assertRaises(ValueError, lambda:list(binary_records(path,512)))
            r = decode_record(GOLDEN)
            path = Path(d)/"sample.txt"
            path.write_text(f"fen {r.fen}\nmove {r.move}\nscore {r.raw_score}\nply {r.ply}\nresult {r.result}\ne\n")
            self.assertEqual(list(plain_records(path)), [r])
            path.write_text("fen incomplete\n")
            self.assertRaises(ValueError, lambda:list(plain_records(path)))

    def test_plain_fen_guard(self):
        validate_fen(START)
        self.assertRaises(ValueError, validate_fen, START.replace("4K4", "9"))
        self.assertRaises(ValueError, validate_fen, START.replace("4K4", "4Q4"))

    @unittest.skipUnless(importlib.util.find_spec("pyffish"), "pyffish unavailable")
    def test_real_rules_and_trainer_validation(self):
        from rules import inspect
        from pipeline import validate_row
        rec = replace(decode_record(GOLDEN), fen=START)
        self.assertIsNotNone(validate_row(to_row(rec, inspect, .25)))


if __name__ == "__main__":
    unittest.main()
