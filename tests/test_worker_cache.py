import os,sys,types,unittest
from unittest.mock import patch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import START
try:
    import pyffish
except ImportError:
    stub=types.ModuleType("rules");stub.inspect=None
    with patch.dict(sys.modules,{"rules":stub}):
        import worker
else:
    import worker

class CacheTests(unittest.TestCase):
    def fake_worker(self,limit=2):
        with patch.dict(os.environ,{"JZ_MODEL":"","JZ_EVAL_CACHE":str(limit)}):
            return worker.Worker()
    def test_history_noise_and_duplicate_batch(self):
        w=self.fake_worker()
        p={"fen":START,"moves":[]}
        with patch.object(worker,"inspect",return_value=(START,["a1a2","b1b2"],None)) as f:
            r=w.evaluate([p,dict(p,noise=True,seed=1),dict(p,noise=True,seed=2)])
            self.assertEqual(f.call_count,1)
            self.assertEqual(r[0]["priors"],[.5,.5])
            self.assertNotEqual(r[1]["priors"],r[2]["priors"])
            self.assertEqual(w.evaluate([p])[0],r[0]);self.assertEqual(f.call_count,1)
            w.evaluate([dict(p,moves=["e2e2"])])
            self.assertEqual(f.call_count,2)
            w.evaluate([dict(p,moves=["e2e2","e9e9"])])
            self.assertEqual(len(w.cache),2)
            w.evaluate([p]);self.assertEqual(f.call_count,4)
    def test_terminal_and_disable(self):
        w=self.fake_worker(0);p={"fen":START,"moves":[],"noise":True}
        with patch.object(worker,"inspect",return_value=(START,[],0.)) as f:
            self.assertTrue(w.evaluate([p,p])[0]["terminal"])
            self.assertEqual(f.call_count,1)
            w.evaluate([p]);self.assertEqual(f.call_count,2)
            self.assertEqual(len(w.cache),0)


class PackedOutputTests(unittest.TestCase):
    def test_indices_preserve_order_and_pass(self):
        from common import index
        import numpy as np
        legals=[["a10i1","e2e2"],["b1c3"]]
        np.testing.assert_array_equal(worker.legal_indices(legals),[[index("a10i1"),index("e2e2")],[index("b1c3"),0]])
    def test_packed_matches_full_logits(self):
        try:
            import torch
        except ImportError:self.skipTest("requires torch")
        import numpy as np
        from common import index
        torch.manual_seed(42)
        for device in ["cpu"]+(["cuda"] if torch.cuda.is_available() else []):
            logits=torch.randn(3,8100,device=device)
            values=torch.randn(3,3,device=device)
            legals=[["a10i1","e2e2"],["b1c3"],["e9e9","a1a2","b1b2"]]
            with torch.inference_mode():
                packed,wdl=worker.packed_outputs(torch,logits,values,legals)
                full=logits.float().cpu().numpy()
                np.testing.assert_array_equal(wdl,values.float().softmax(dim=1).cpu().numpy())
                for j,moves in enumerate(legals):
                    np.testing.assert_array_equal(packed[j,:len(moves)],full[j,[index(m) for m in moves]])
