import unittest,random,sys,tempfile
from unittest.mock import patch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
class Encoding(unittest.TestCase):
    def test_precision_default_and_override(self):
        with patch.dict(os.environ,{"JZ_PRECISION":"fp32"}):
            self.assertFalse(amp_enabled("cuda"))
            os.environ.pop("JZ_PRECISION")
            self.assertFalse(amp_enabled("cuda:0"))
        with patch.dict(os.environ,{"JZ_PRECISION":"FP16"}):
            self.assertTrue(amp_enabled("cuda:0"))
            self.assertFalse(amp_enabled("cpu"))
        with patch.dict(os.environ,{"JZ_PRECISION":"bad"}):
            with self.assertRaises(ValueError):amp_enabled("cuda")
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
    def test_balanced_openings(self):
        a=balanced_start_fens(random.Random(23))
        b=balanced_start_fens(random.Random(23))
        self.assertEqual(a,b)
        self.assertEqual(len(set(a)),16)
        self.assertEqual(set(a),{start_fen(random.Random(i)) for i in range(1000)})
    def test_openings(self):
        rng=random.Random(42);fens={start_fen(rng) for _ in range(1000)}
        self.assertEqual(len(fens),16)
        for fen in fens:self.assertEqual(features(fen)[:14].sum(),32)
    def test_targets(self):
        for score in [-2000,-100,0,100,2000]:
            p=wdl(score);self.assertAlmostEqual(sum(p),1);self.assertTrue(all(0<=v<=1 for v in p))
        self.assertEqual(result_wdl(-1),[0,0,1])
class Checkpoint(unittest.TestCase):
    def test_windows_transient_sharing_violation(self):
        with tempfile.TemporaryDirectory() as d:
            target=Path(d)/"data.jsonl";save_rows(target,[{"n":1}])
            replace=os.replace;attempts=[]
            def flaky(src,dst):
                if Path(dst)==target:
                    attempts.append(1)
                    if len(attempts)<3:raise PermissionError("mock WinError 5")
                return replace(src,dst)
            with patch("common.os.replace",side_effect=flaky),patch("common.time.sleep"):
                save_rows(target,[{"n":1},{"n":2}])
            self.assertEqual(len(attempts),3)
            self.assertEqual(list(load_rows([target])),[{"n":1},{"n":2}])
    def test_persistent_lock_preserves_last_valid_and_staged_rows(self):
        with tempfile.TemporaryDirectory() as d:
            target=Path(d)/"data.jsonl";save_rows(target,[{"n":1}])
            replace=os.replace
            def locked(src,dst):
                if Path(dst)==target:raise PermissionError("mock WinError 5")
                return replace(src,dst)
            with patch("common.os.replace",side_effect=locked),patch("common.time.sleep"):
                with self.assertRaisesRegex(PermissionError,"Staged data retained"):
                    save_rows(target,[{"n":1},{"n":2}])
            self.assertEqual(list(load_rows([target])),[{"n":1}])
            self.assertEqual(list(load_rows([target.with_name("data.jsonl.tmp")])),[{"n":1},{"n":2}])
if __name__=="__main__":unittest.main()
