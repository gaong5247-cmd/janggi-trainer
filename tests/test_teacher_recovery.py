import contextlib, io, sys, tempfile, types, unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import START,load_rows
from clients import Teacher
try:
    import pyffish
    HAS_RULES=True
except ImportError:
    HAS_RULES=False
    # Permit local control-flow tests without native dependencies.
    stub=types.ModuleType("rules");stub.inspect=None;stub.random_opening=None
    with patch.dict(sys.modules,{"rules":stub}):import pipeline
else:
    import pipeline

GOOD={"move":"a1a2","kind":"cp","score":10,"depth":2}
class FakeTeacher:
    def __init__(self,*_):self.game=0;self.retry=0
    def __enter__(self):return self
    def __exit__(self,*_):pass
    def newgame(self):self.game+=1
    def analyse(self,*_):
        return "a1a2",[] if self.game in (2,3) else [GOOD]
    def analyse_single(self,*_):
        self.retry+=1
        return "a1a2",[GOOD] if self.game==3 else []

def fake_parallel_init(a,stop):
    # Runs in real spawned subprocesses, including Windows. Fake only the
    # board and UCI engine; the actual worker scheduler and file writer run.
    pipeline._STOP=stop
    pipeline._FSF=FakeTeacher()
    pipeline.start_fen=lambda rng:START
    pipeline.random_opening=lambda fen,rng,n:[]
    pipeline.inspect=lambda fen,moves:(START,["a1a2"],None)
    pipeline._FSF.analyse=lambda *args:("a1a2",[GOOD])

class Recovery(unittest.TestCase):
    def args(self,out,positions=2,resume=False):
        return SimpleNamespace(out=out,positions=positions,resume_data=resume,seed=42,fsf="fake",threads=2,multipv=8,hash_mb=64,evalfile=None,nodes=2000,temperature=100,max_plies=1,max_empty_games=3)
    def test_skip_and_retry_then_resume(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/"teacher.jsonl";fake=FakeTeacher()
            def inspect(fen,moves):return START,["a1a2"],0. if fake.game==2 else None
            with patch.object(pipeline,"Teacher",return_value=fake),patch.object(pipeline,"start_fen",return_value=START),patch.object(pipeline,"random_opening",return_value=[]),patch.object(pipeline,"inspect",side_effect=inspect):
                pipeline.teacher_data(self.args(out))
                self.assertEqual(fake.game,3)
                self.assertEqual(fake.retry,1)
                old=list(load_rows([out]));self.assertEqual(len(old),2)
                pipeline.teacher_data(self.args(out,3,True))
                new=list(load_rows([out]));self.assertEqual(new[:2],old);self.assertEqual(len(new),3)
    def test_checkpoint_survives_failure(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/"teacher.jsonl";fake=FakeTeacher()
            def inspect(fen,moves):
                if fake.game==2:raise RuntimeError("simulated crash")
                return START,["a1a2"],None
            with patch.object(pipeline,"Teacher",return_value=fake),patch.object(pipeline,"start_fen",return_value=START),patch.object(pipeline,"random_opening",return_value=[]),patch.object(pipeline,"inspect",side_effect=inspect):
                with self.assertRaisesRegex(RuntimeError,"simulated crash"):pipeline.teacher_data(self.args(out,3))
                self.assertEqual(len(list(load_rows([out]))),1)
    def test_empty_guard(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/"teacher.jsonl";fake=FakeTeacher()
            with patch.object(pipeline,"Teacher",return_value=fake),patch.object(pipeline,"start_fen",return_value=START),patch.object(pipeline,"random_opening",return_value=[]),patch.object(pipeline,"inspect",return_value=(START,[],0.)):
                with self.assertRaisesRegex(RuntimeError,"too many consecutive"):pipeline.teacher_data(self.args(out))
                self.assertEqual(fake.game,3)
    def test_valid_pending_snapshot_recovery(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/"teacher.jsonl"
            first=pipeline.row("g:1",START,[],["a1a2"],[("a1a2",1.)],[.5,.2,.3],"fsf")
            second=dict(first,game="g:2")
            pipeline.save_rows(out,[first])
            staged=out.with_name(out.name+".tmp")
            pipeline.save_rows(staged,[first,second])
            recovered=pipeline.recover_teacher_snapshot(out,[first],3)
            self.assertEqual(recovered,[first,second])
            self.assertEqual(list(load_rows([out])),recovered)
    def test_invalid_pending_snapshot_is_not_promoted(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/"teacher.jsonl"
            first=pipeline.row("g:1",START,[],["a1a2"],[("a1a2",1.)],[.5,.2,.3],"fsf")
            pipeline.save_rows(out,[first])
            staged=out.with_name(out.name+".tmp")
            staged.write_text('{"bad":',encoding="utf-8")
            self.assertEqual(pipeline.recover_teacher_snapshot(out,[first],3),[first])
            self.assertEqual(list(load_rows([out])),[first])
    def test_worker_budget(self):
        self.assertEqual(pipeline.teacher_workers(0,1,100,cpus=16),(16,16))
        self.assertEqual(pipeline.teacher_workers(0,2,100,cpus=16),(8,16))
        self.assertEqual(pipeline.teacher_workers(4,1,100,cpus=16),(4,16))
        self.assertEqual(pipeline.teacher_workers(0,1,2,cpus=16),(2,16))
    @unittest.skipUnless(HAS_RULES,"spawn test requires pyffish installed")
    def test_parallel_spawn_exact_target(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/"parallel.jsonl"
            a=self.args(out,positions=9);a.workers=2;a.threads=1
            with patch.object(pipeline,"init_teacher_worker",fake_parallel_init):
                pipeline.teacher_data(a)
            rows=list(load_rows([out]))
            self.assertEqual(len(rows),9)
            self.assertEqual(len(set(r["game"] for r in rows)),9)
            for r in rows:pipeline.validate_row(r)
    def test_exact_pv_uses_consistent_depth(self):
        t=object.__new__(Teacher);t.timeout=1
        t.send=lambda _:None
        lines=iter(["info depth 2 multipv 1 score cp 30 pv a1a2","info depth 2 multipv 2 score cp 20 pv b1b2",
                    "info depth 3 multipv 1 score cp 40 lowerbound pv a1a2","info depth 3 multipv 2 score cp 29 pv b1b2",
                    "bestmove a1a2"])
        t.recv=lambda _:next(lines)
        best,pvs=t.analyse(START,[],2000)
        self.assertEqual(best,"a1a2")
        self.assertEqual({x["depth"] for x in pvs},{2})
        self.assertEqual(len(pvs),2)
if __name__=="__main__":unittest.main()
