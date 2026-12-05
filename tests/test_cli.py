import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path

from pcs_annotator.cli import main
from test_backends import FakeServer

FUNC = "void f(int *p)\n{\n    if (p)\n        p[0] = 1;\n}"


class TestCLI(unittest.TestCase):
    def setUp(self):
        os.environ["PCS_TEST_KEY"] = "k"
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def run_cli(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            main(list(args))
        return out.getvalue()

    def test_calibrate_then_predict(self):
        srv = FakeServer()                       # always answers "<label>Real</label> #n": parsed as no vuln label
        common = ["--task", "vuln", "--model", "m", "--base-url", srv.url, "--key-env", "PCS_TEST_KEY",
                  "--cache", str(self.d / "c.sqlite")]
        (self.d / "cal.jsonl").write_text("\n".join(json.dumps({"input": FUNC, "gold": g}) for g in (1, 0)))
        out = self.run_cli("calibrate", *common, "--data", str(self.d / "cal.jsonl"), "--out", str(self.d / "w.json"))
        self.assertIn("weights", json.loads(out))
        self.assertTrue((self.d / "w.json").exists())
        (self.d / "f.c").write_text(FUNC)
        n_before = len(srv.requests)
        out = self.run_cli("predict", *common, "--input", str(self.d / "f.c"), "--weights", str(self.d / "w.json"))
        srv.close()
        r = json.loads(out.splitlines()[0])
        self.assertEqual((r["prediction"], r["confidence"]), (None, 0.0))   # unreadable label -> confidence 0
        self.assertEqual(len(srv.requests), n_before)                       # same prompts: served from the cache


if __name__ == "__main__":
    unittest.main()
