import unittest,random,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
class Encoding(unittest.TestCase):
    def test_indices(self):
        self.assertEqual({index(from_index(i)) for i in range(ACTION_SIZE)},set(range(ACTION_SIZE)))
        self.assertEqual(from_index(index("a10i1")),"a10i1")
        self.assertEqual(from_index(index("e2e2")),"e2e2")
    def test_features(self):
        x=features(START,["e2e2"])
        self.assertEqual(x.shape,(24,10,9))
        self.assertEqual(x[:14].sum(),32)
        self.assertEqual(x[14].sum(),90)
        self.assertEqual(x[16,1,4],1)
        self.assertEqual(x[17,1,4],1)
    def test_openings(self):
        rng=random.Random(42);fens={start_fen(rng) for _ in range(1000)}
        self.assertEqual(len(fens),16)
        for fen in fens:self.assertEqual(features(fen)[:14].sum(),32)
    def test_targets(self):
        for score in [-2000,-100,0,100,2000]:
            p=wdl(score);self.assertAlmostEqual(sum(p),1);self.assertTrue(all(0<=v<=1 for v in p))
        self.assertEqual(result_wdl(-1),[0,0,1])
if __name__=="__main__":unittest.main()
