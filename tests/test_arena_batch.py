import random
import unittest
from types import SimpleNamespace
from arena_batch import batched_pairs, evidence, sequential_decision, paired_openings

class FakeEngine:
    def __init__(self,name):self.name=name;self.batches=[]
    def search(self,positions,visits):
        self.batches.append((len(positions),visits))
        return [{"bestmove":str(len(p["moves"]))+self.name} for p in positions]

def fake_inspect(fen,moves):
    # Different game lengths force out-of-order completion.
    length=int(fen)
    if len(moves)>=length:
        # side-to-move lost if the last move belongs to candidate; otherwise won
        return fen,[],(-1 if moves[-1].endswith("C") else 1)
    return fen,[str(len(moves))+"C",str(len(moves))+"O"],None

class BatchTests(unittest.TestCase):
    def test_parallel_matches_serial_and_uses_batch(self):
        openings=[("5",[]),("2",[]),("4",["opening"]),("3",[]),("6",[])]
        def run(parallel):
            a=SimpleNamespace(pairs=len(openings),arena_parallel=parallel,visits=16,opponent_visits=12,max_plies=20)
            c,o=FakeEngine("C"),FakeEngine("O")
            out=list(batched_pairs(a,openings,c,o,fake_inspect))
            self.assertTrue(all(v==16 for _,v in c.batches))
            self.assertTrue(all(v==12 for _,v in o.batches))
            return out,c,o
        x,_,_=run(2);y,c,o=run(8)
        self.assertEqual(x,y)
        self.assertEqual(len(y),len(openings))
        self.assertGreater(max(n for n,_ in c.batches),1)
        self.assertGreater(max(n for n,_ in o.batches),1)
    def test_refills_before_slow_pair_finishes(self):
        seen=[]
        class Tracking(FakeEngine):
            def search(self,positions,visits):
                seen.extend((p["fen"],len(p["moves"])) for p in positions)
                return super().search(positions,visits)
        a=SimpleNamespace(pairs=3,arena_parallel=4,visits=8,opponent_visits=None,max_plies=20)
        g=batched_pairs(a,[("10",[]),("2",[]),("3",[])],Tracking("C"),Tracking("O"),fake_inspect)
        next(g)
        # Pair 3 must have been searched even before pair 1 was counted.
        self.assertIn(("3",0),seen)
        self.assertLess(seen.index(("3",0)),seen.index(("10",9)))
        self.assertEqual(len(list(g)),2)

    def test_capped_and_pair_order(self):
        a=SimpleNamespace(pairs=3,arena_parallel=6,visits=8,opponent_visits=None,max_plies=3)
        out=list(batched_pairs(a,[("10",[]),("2",[]),("1",[])],FakeEngine("C"),FakeEngine("O"),fake_inspect))
        self.assertEqual(out[0],([.5,.5],2))
        self.assertEqual(out[1][1],0)
        self.assertEqual(out[2][1],0)
    def test_sequential(self):
        self.assertIsNone(sequential_decision([[1,1]]*19,0))
        self.assertEqual(sequential_decision([[1,1]]*20,0),"early_promote")
        self.assertIsNone(sequential_decision([[1,1]]*20,1))
        self.assertEqual(sequential_decision([[0,0]]*12,0),"early_reject")
        self.assertIsNone(sequential_decision([[1,0]]*48,0))
        win,loss=evidence([[1,1]]*20)
        self.assertGreater(win,20);self.assertLess(loss,1)
        self.assertEqual(evidence([]),(1.,1.))
    def test_early_close(self):
        a=SimpleNamespace(pairs=20,arena_parallel=8,visits=8,opponent_visits=None,max_plies=20)
        g=batched_pairs(a,[("1",[])]*20,FakeEngine("C"),FakeEngine("O"),fake_inspect)
        self.assertEqual(len(next(g)[0]),2)
        g.close()

if __name__=="__main__":unittest.main()
