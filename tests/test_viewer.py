import base64
import json
import queue
import struct
import unittest
from unittest.mock import Mock
from viewer import ASSETS, PIECES, LiveViewer, game_view, move_squares, parse_fen

FEN = "rnba1abnr/4k4/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/4K4/RNBA1ABNR w - - 0 1"


class ViewerTests(unittest.TestCase):
    def test_board_and_coordinates(self):
        board, turn = parse_fen(FEN)
        self.assertEqual((len(board), len(board[0]), turn), (10, 9, "w"))
        self.assertEqual((board[0][0], board[8][4], board[9][8]), ("r", "K", "R"))
        self.assertEqual(sum(p is not None for row in board for p in row), 32)
        self.assertEqual(move_squares("a10i1"), ((0,0),(8,9)))
        self.assertEqual(move_squares("e2e2"), ((4,8),(4,8)))
        self.assertEqual(move_squares(""), ())

    def test_bundled_pngs(self):
        data = json.loads(ASSETS.read_text())
        self.assertEqual(set(data), set(PIECES))
        for data64 in data.values():
            raw = base64.b64decode(data64, validate=True)
            self.assertEqual(raw[:8], b"\x89PNG\r\n\x1a\n")
            self.assertEqual(struct.unpack(">II", raw[16:24]), (62,62))

    def test_nonblocking(self):
        viewer = LiveViewer(False)
        game = game_view(dict(id="example:2", moves=["e2e2"]), FEN)
        self.assertEqual((game["id"], game["last"], game["ply"]), ("2","e2e2",1))
        viewer.process = Mock()
        viewer.process.is_alive.return_value = True
        viewer.messages = queue.Queue(maxsize=1)
        args = dict(launched=2,complete=0,truncated=0,rows=0,total=8,visits=128)
        viewer.publish([game], **args)
        self.assertEqual(viewer.messages.get_nowait()["games"], [game])
        viewer.messages.put_nowait("full")
        viewer.last = 0
        viewer.publish([game], **args)
        self.assertEqual(viewer.messages.get_nowait(), "full")
        viewer.process.is_alive.return_value = False
        viewer.publish([game], **args)
        self.assertTrue(viewer.messages.empty())


if __name__ == "__main__":
    unittest.main()
