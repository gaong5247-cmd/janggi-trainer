import unittest,os,sys,random
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
try:
    import pyffish,torch
    HAVE=True
except ImportError:HAVE=False
@unittest.skipUnless(HAVE,"requires torch + pyffish")
class Integration(unittest.TestCase):
    def test_rules_and_moves(self):
        from rules import inspect
        fen=start_fen(random.Random(1))
        current,moves,terminal=inspect(fen,[])
        self.assertIsNone(terminal)
        self.assertIn("e2e2",moves)
        for move in moves:
            self.assertEqual(from_index(index(move)),move)
        new,_,_=inspect(fen,["e2e2"])
        self.assertEqual(new.split()[1],"b")
    def test_net(self):
        from model import JanggiNet
        net=JanggiNet(channels=16,blocks=1)
        x=torch.from_numpy(np.stack([features(START)]*2))
        p,v=net(x);self.assertEqual(tuple(p.shape),(2,8100));self.assertEqual(tuple(v.shape),(2,3))
        (p.square().mean()+v.square().mean()).backward()
        self.assertTrue(all(torch.isfinite(x.grad).all() for x in net.parameters() if x.grad is not None))
    @unittest.skipUnless(os.environ.get("JZ_TEST_ENGINE"),"requires built engine")
    def test_search(self):
        from clients import Engine
        from rules import inspect
        with Engine(os.environ["JZ_TEST_ENGINE"],os.environ.get("JZ_TEST_MODEL"),"cpu") as e:
            reports=e.search([{"fen":START,"moves":[]},{"fen":START,"moves":["e2e2"]}],12,False)
        for r,h in zip(reports,[[],["e2e2"]]):
            _,legal,_=inspect(START,h)
            self.assertEqual(set(m["move"] for m in r["policy"]),set(legal))
            self.assertIn(r["bestmove"],legal)
            self.assertEqual(sum(m["visits"] for m in r["policy"]),11)
if __name__=="__main__":unittest.main()
