import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import expert_next

class ExpertNextTests(unittest.TestCase):
    def test_candidate_workflow_never_overwrites_champion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);champ=root/"expertlow.pt";teacher=root/"teacher.jsonl"
            engine=root/"engine.exe";fsf=root/"fsf.exe";run=root/"experiment"
            replay=root/"older.jsonl"
            for f in (champ,teacher,engine,fsf,replay):f.write_bytes(b"original")
            def fake_run(cmd,**kwargs):
                stage=cmd[2];out=Path(cmd[cmd.index("--out")+1])
                if stage=="arena":out.write_text(json.dumps({"promote":True,"decision":"promoted"}))
                else:out.write_bytes(b"candidate result")
            with patch.object(expert_next.subprocess,"run",side_effect=fake_run) as call:
                expert_next.main(["--champion",str(champ),"--teacher-data",str(teacher),"--engine",str(engine),
                                  "--fsf",str(fsf),"--replay",str(replay),"--run",str(run),"--workers","2","--seed","10"])
            commands=[c.args[0] for c in call.call_args_list]
            self.assertEqual([c[2] for c in commands],["selfplay","reanalyse","train","arena"])
            self.assertIn("--balanced-openings",commands[0])
            self.assertEqual(commands[0][commands[0].index("--games")+1],"128")
            self.assertEqual(commands[1][commands[1].index("--positions")+1],"4096")
            self.assertIn(str(replay),commands[1])
            self.assertEqual(commands[2][commands[2].index("--lr")+1],"0.0001")
            self.assertIn(str(run/"reanalysed.jsonl"),commands[2])
            self.assertNotIn(str(run/"selfplay.jsonl"),commands[2])
            self.assertEqual(commands[3][commands[3].index("--opponent")+1],str(champ))
            self.assertTrue((run/"candidate.pt").is_file())
            self.assertEqual(champ.read_bytes(),b"original")
            self.assertEqual(json.loads((run/"settings.json").read_text())["seed"],10)
