import sys,types,unittest
from types import SimpleNamespace
from unittest.mock import patch
try:
    import pyffish
except ImportError:
    stub=types.ModuleType("rules");stub.inspect=None;stub.random_opening=None
    with patch.dict(sys.modules,{"rules":stub}):import pipeline
else:
    import pipeline

class ScreenTests(unittest.TestCase):
    def args(self):
        return SimpleNamespace(screen_pairs=6,screen_visits=8,screen_min_score=.55,pairs=24,visits=16,opponent_visits=None,seed=45,sequential=False,out=None)
    def test_reject_skips_full(self):
        a=self.args()
        with patch.object(pipeline,"arena_match",return_value=dict(score=.5,capped=0,promote=True,pairs=6)) as runner:
            report=pipeline.arena(a)
        self.assertEqual(runner.call_count,1)
        self.assertFalse(report["promote"])
        self.assertFalse(report["full_gate_run"])
        self.assertEqual(report["decision"],"screen_reject")
    def test_pass_runs_independent_full_gate(self):
        a=self.args()
        with patch.object(pipeline,"arena_match",side_effect=[dict(score=.75,capped=0,promote=False,pairs=6),dict(score=.52,capped=0,promote=False,pairs=24)]) as runner:
            report=pipeline.arena(a)
        screen,full=[c.args[0] for c in runner.call_args_list]
        self.assertEqual((screen.visits,screen.pairs),(8,6))
        self.assertEqual((full.visits,full.pairs),(16,24))
        self.assertNotEqual(screen.seed,full.seed)
        self.assertFalse(report["promote"])
        self.assertTrue(report["full_gate_run"])
        self.assertEqual(report["screen"]["decision"],"screen_pass")
    def test_preserve_legacy(self):
        a=self.args();a.screen_pairs=0
        with patch.object(pipeline,"arena_match",return_value={"promote":True}) as runner:
            self.assertTrue(pipeline.arena(a)["promote"])
        runner.assert_called_once_with(a)
