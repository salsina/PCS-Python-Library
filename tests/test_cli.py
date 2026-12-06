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

    def test_text_rewriter_defaults(self):
        srv = FakeServer()
        out = self.run_cli("predict", "--task", "text", "--preset", "news", "--model", "m", "--base-url", srv.url,
                           "--key-env", "PCS_TEST_KEY", "--cache", "", "--input", str(self._text_file()))
        srv.close()
        self.assertEqual(json.loads(out.splitlines()[0])["prediction"], "Real")
        rw = [r["body"] for r in srv.requests if r["body"]["model"] == "openai/gpt-6-luna"]
        self.assertEqual(len(rw), 3)                                        # M1-M3, once each
        self.assertTrue(all("temperature" not in b and b["max_tokens"] == 1500 for b in rw))
        self.assertIn("every eligible sentence", rw[0]["messages"][0]["content"])

    def test_original_prompts_option(self):
        srv = FakeServer()
        self.run_cli("predict", "--task", "text", "--preset", "news", "--model", "m", "--base-url", srv.url,
                     "--key-env", "PCS_TEST_KEY", "--cache", "", "--input", str(self._text_file()),
                     "--mr-prompts", "original", "--rewriter", "meta-llama/llama-3.1-8b-instruct",
                     "--rewriter-temperature", "0.2", "--rewriter-max-tokens", "800")
        srv.close()
        rw = [r["body"] for r in srv.requests if r["body"]["model"] == "meta-llama/llama-3.1-8b-instruct"]
        self.assertEqual(len(rw), 3)
        self.assertTrue(all(b["temperature"] == 0.2 and b["max_tokens"] == 800 for b in rw))
        self.assertTrue(rw[0]["messages"][0]["content"].startswith("Review the text below"))

    def _text_file(self):
        p = self.d / "t.txt"
        p.write_text("The committee approved the plan.")
        return p


if __name__ == "__main__":
    unittest.main()
