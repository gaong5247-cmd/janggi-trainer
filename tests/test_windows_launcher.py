import unittest,tempfile,sys
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import windows_launcher as w

class LauncherTest(unittest.TestCase):
    def test_settings_defaults_and_roundtrip(self):
        with tempfile.TemporaryDirectory() as d, patch.object(w,"SETTINGS",Path(d)/"settings.json"):
            c=w.read_settings()
            self.assertEqual(c["batch"],128)
            c["engine"]="C:/some folder/engine.exe"
            w.write_settings(c)
            self.assertEqual(w.read_settings()["engine"],c["engine"])
    def test_cli_commands(self):
        c=dict(w.DEFAULTS); c["engine"]="a path/janggi-zero.exe"; c["evalfile"]="a path/janggi.nnue"
        cmds={k:[str(x) for x in w.arguments(c,k)] for k in w.STAGES}
        self.assertIn("--evalfile",cmds["teacher"])
        self.assertNotIn("--fsf",cmds["selfplay"])
        self.assertIn("--resume",cmds["train_next"])
        self.assertIn("--opponent",cmds["gate"])
        self.assertIn("--generations",cmds["cycle"])
        e=cmds["selfplay"].index("--engine")
        self.assertTrue(cmds["selfplay"][e+1].endswith(str(Path("a path/janggi-zero.exe"))))
        self.assertNotIn("--teacher-fraction",cmds["train"])
    def test_existing_output_is_protected(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/"existing.pt";out.touch()
            with patch.object(w,"require_venv"),patch.object(w,"run") as r:
                with self.assertRaisesRegex(RuntimeError,"Output already exists"):
                    w.launch("train",["--out",str(out)])
                r.assert_not_called()
                w.launch("train",["--out",str(out),"--overwrite"])
                self.assertNotIn("--overwrite",r.call_args.args[0])
    def test_bats_are_ascii_crlf(self):
        for f in w.ROOT.glob("*.bat"):
            b=f.read_bytes();b.decode("ascii")
            self.assertIn(b"\r\n",b)
            self.assertNotIn(b"\n",b.replace(b"\r\n",b""))
if __name__=="__main__":unittest.main()
