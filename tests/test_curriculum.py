import argparse, json, random, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from adaptive import strict_teacher_mix,teacher_target
from curriculum_policy import advance,validated_promotion
import curriculum

WIN=dict(promote=True,full_gate_run=True,pairs=24,capped=0,paired_lower_95=.60,score=.70,decision="promote")
LOSS=dict(promote=False,full_gate_run=False,pairs=6,capped=0,score=.42,decision="screen_reject")

class PolicyTests(unittest.TestCase):
    def test_nominal_path_reaches_zero_only_with_gates(self):
        ratio=.85;stalls=0
        for g in range(1,101):
            new,stalls,_=advance(ratio,stalls,g,WIN)
            self.assertLessEqual(new,ratio)
            self.assertLessEqual(ratio-new,.020001)
            ratio=new
        self.assertEqual(ratio,0.)
    def test_failure_hold_then_recovery(self):
        ratio=.85;stalls=0
        for g in range(1,3):
            ratio,stalls,why=advance(ratio,stalls,g,LOSS)
            self.assertEqual(ratio,.85)
        ratio,stalls,why=advance(ratio,stalls,3,LOSS)
        self.assertEqual((ratio,stalls,why),(.88,0,"recovery_after_stall"))
        self.assertEqual(advance(.89,2,4,LOSS)[0],.90)
        self.assertEqual(advance(.20,0,99,WIN)[0],.18)
        self.assertEqual(advance(.0,2,101,LOSS)[0],.03)
    def test_no_promotion_from_weak_screen(self):
        self.assertFalse(validated_promotion(dict(WIN,full_gate_run=False)))
        self.assertFalse(validated_promotion(dict(WIN,pairs=6)))
        self.assertFalse(validated_promotion(dict(WIN,capped=1)))
        self.assertFalse(validated_promotion(dict(WIN,paired_lower_95=.50)))

class MixtureTests(unittest.TestCase):
    def rows(self,teacher,own,reanalysis=0):
        return ([dict(id=f"t{i}",source="fsf") for i in range(teacher)]
                +[dict(id=f"o{i}",source="selfplay") for i in range(own)]
                +[dict(id=f"r{i}",source="selfplay",target_source="fsf_reanalysis") for i in range(reanalysis)])
    def test_strict_target_and_budget(self):
        rows=self.rows(100,100,100)
        r=strict_teacher_mix(rows,.85,random.Random(1),100,.55)
        self.assertEqual(len(r),100)
        self.assertEqual(sum(map(teacher_target,r)),85)
        self.assertEqual(sum(x.get("target_source")=="fsf_reanalysis" for x in r),47)
        self.assertEqual(len({x["id"] for x in r}),100)
        self.assertEqual(r,strict_teacher_mix(rows,.85,random.Random(1),100,.55))
    def test_teacher_shortage_downsamples_own_not_ratio(self):
        r=strict_teacher_mix(self.rows(8,100),.8,random.Random(1))
        self.assertEqual(len(r),10);self.assertEqual(sum(map(teacher_target,r)),8)
    def test_zero_excludes_teacher_and_reanalysis(self):
        r=strict_teacher_mix(self.rows(100,25,100),0,random.Random(1),18)
        self.assertEqual(len(r),18);self.assertFalse(any(map(teacher_target,r)))
        with self.assertRaises(ValueError):strict_teacher_mix(self.rows(0,100),.9,random.Random(1))

class DriverTests(unittest.TestCase):
    def test_interrupt_resume_promote_reject_never_overwrites_source(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);run=root/"run"
            source=root/"expertlow.pt";teacher=root/"teacher.jsonl";engine=root/"jz.exe";fsf=root/"fsf.exe"
            for f in (source,teacher,engine,fsf):f.write_text("original")
            calls=[];gates=0;failed=False
            def fake(cmd,**kw):
                nonlocal gates,failed
                stage=cmd[2];out=Path(cmd[cmd.index("--out")+1]);calls.append((stage,out.parent.name,cmd))
                if stage=="selfplay":out.write_text("row\n"*10)
                elif stage=="reanalyse":out.write_text("analysed")
                elif stage=="train":
                    if not failed:
                        failed=True;out.write_text("interrupted candidate");raise KeyboardInterrupt
                    out.write_text("trained-"+out.parent.name)
                elif stage=="arena":
                    gates+=1;out.write_text(json.dumps(WIN if gates==1 else LOSS))
            args=["--run",str(run),"--champion",str(source),"--teacher-data",str(teacher),
                  "--engine",str(engine),"--fsf",str(fsf),"--generations","2","--workers","1"]
            with patch.object(curriculum.subprocess,"run",side_effect=fake):
                with self.assertRaises(KeyboardInterrupt):curriculum.main(args)
                self.assertFalse((run/"gen_001/candidate.pt").exists())
                self.assertFalse((run/"curriculum.lock").exists())
                curriculum.main(["--run",str(run),"--resume"])
            state=json.loads((run/"state.json").read_text())
            self.assertEqual(state["generation"],2)
            self.assertEqual(state["promotions"],1)
            self.assertEqual(state["champion"],str(Path("gen_001/candidate.pt")))
            self.assertEqual(state["teacher_ratio"],.8415)
            self.assertEqual(source.read_text(),"original")
            self.assertEqual((run/"champion.pt").read_text(),"trained-gen_001")
            self.assertEqual(sum(s=="selfplay" and g=="gen_001" for s,g,_ in calls),1)
            self.assertEqual(sum(s=="reanalyse" and g=="gen_001" for s,g,_ in calls),1)
            train2=next(cmd for s,g,cmd in calls if s=="train" and g=="gen_002")
            self.assertIn("--strict-teacher-fraction",train2)
            self.assertIn(str(run/"gen_001/reanalysed.jsonl"),train2)
            self.assertNotIn(str(run/"gen_001/selfplay.jsonl"),train2)
    def test_pure_selfplay_uses_raw_not_fsf(self):
        with tempfile.TemporaryDirectory() as d:
            run=Path(d);(run/"initial.pt").write_text("initial")
            prior=run/"gen_001";prior.mkdir()
            for f in ("selfplay.jsonl","reanalysed.jsonl"):(prior/f).write_text("row")
            a=curriculum.parser().parse_args(["--run",str(run),"--generations","2"])
            a.workers=1
            state=dict(generation=1,teacher_ratio=0.,stalls=0,promotions=0,
                       champion="initial.pt",replay=[str(Path("gen_001/reanalysed.jsonl"))],history=[])
            calls=[]
            def fake(*args):
                calls.append(args);out=Path(args[-1])
                out.write_text(json.dumps(LOSS) if args[0]=="arena" else "row")
            curriculum.run_generation(a,run,state,fake)
            self.assertNotIn("reanalyse",[x[0] for x in calls])
            train=next(x for x in calls if x[0]=="train")
            self.assertIn(prior/"selfplay.jsonl",train)
            self.assertNotIn(prior/"reanalysed.jsonl",train)
            self.assertEqual(train[train.index("--teacher-fraction")+1],0.)

if __name__=="__main__":unittest.main()
