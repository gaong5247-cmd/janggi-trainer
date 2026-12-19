import random,unittest
from adaptive import policy_weight,teacher_target,search_groups,select_positions,replay_position,reanalyse_one
from common import START,index

def sample(game="g",fen=START):
    return dict(game=game,fen=fen,history=[],legal=[index("a1a2"),index("b1b2")],
                policy=[[index("a1a2"),.75],[index("b1b2"),.25]],wdl=[0.,0.,1.],source="selfplay",
                policy_weight=0.,search_value=.9)

class FakeTeacher:
    def analyse(self,fen,moves,nodes):
        return "b1b2",[dict(move="a1a2",score=-100,kind="cp"),dict(move="b1b2",score=200,kind="cp")]

class AdaptiveTests(unittest.TestCase):
    def test_groups(self):
        games=list(range(100))
        groups=search_groups(games,4,32,.2,random.Random(1))
        self.assertEqual(sorted(i for g in groups.values() for i,_ in g),list(range(100)))
        self.assertTrue(0<len(groups[32])<100)
        self.assertEqual(list(search_groups(games,4,0,0,random.Random(1))),[4])
    def test_selection(self):
        rows=[sample(str(i%3),START.replace("0 1",f"{i} 1")) for i in range(30)]
        rows.append(dict(rows[0],game="duplicate"))
        chosen=select_positions(rows,9,42)
        self.assertEqual(len(chosen),9);self.assertEqual(len(set(chosen)),9)
        self.assertEqual(len({rows[i]["game"] for i in chosen[:3]}),3)
        self.assertNotIn(30,chosen)
    def test_reanalyse(self):
        r=sample()
        result=reanalyse_one(r,FakeTeacher(),START,[],2000,100.,.5)
        self.assertTrue(teacher_target(result));self.assertEqual(policy_weight(result),1.)
        self.assertEqual(r["policy_weight"],0.)
        self.assertEqual(result["game"],r["game"])
        self.assertAlmostEqual(sum(result["wdl"]),1.)
        self.assertAlmostEqual(sum(p for _,p in result["policy"]),1.)
        self.assertGreater(dict(result["policy"])[index("b1b2")],.9)
    def test_history(self):
        r=sample()
        self.assertIsNotNone(replay_position(r,lambda f,m:(START,["a1a2","b1b2"],None)))
        self.assertIsNone(replay_position(r,lambda f,m:(START,["a1a2"],None)))
        self.assertIsNone(replay_position(r,lambda f,m:(START,[],0.)))
        r["start_fen"]=START;r["full_history"]=["e2e2"]
        def check(f,m):
            self.assertEqual(m,["e2e2"]);return START,["a1a2","b1b2"],None
        self.assertIsNotNone(replay_position(r,check))

class TrainingSmoke(unittest.TestCase):
    def test_train_distill(self):
        try:
            import torch,pyffish
        except ImportError:
            self.skipTest("requires torch and pyffish")
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from model import JanggiNet,load_model
        from common import save_rows
        from pipeline import train
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);arch=dict(channels=8,blocks=1)
            torch.save(dict(format=1,arch=arch,model=JanggiNet(**arch).state_dict()),root/"anchor.pt")
            rows=[dict(sample(str(i)),format=1,variant="janggi",policy_weight=float(i%2)) for i in range(10)]
            save_rows(root/"data.jsonl",rows)
            a=SimpleNamespace(data=[str(root/"data.jsonl")],out=str(root/"new.pt"),resume=str(root/"anchor.pt"),teacher_fraction=None,seed=42,device="cpu",lr=.0002,batch=3,epochs=1,distill_weight=.2,legacy_policy_weight=.25,patience=1)
            train(a)
            _,state=load_model(root/"new.pt","cpu")
            self.assertEqual(state["arch"],arch)
