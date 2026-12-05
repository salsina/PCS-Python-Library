import json
import sys
import unittest
from pathlib import Path

import numpy as np

from pcs_annotator import PCS, Weights
from pcs_annotator.backends import FunctionBackend
from pcs_annotator.tasks import (NEWS_PROMPT, BugLocalization, TextClassification, VulnClassification, parse_label,
                                 parse_line)
from pcs_annotator.transforms import CodeInput, numbered

REPO = Path(__file__).resolve().parents[2]

FUNC = """void helper_0()
{
    int64_t data;
    data = 0LL;
    if(globalReturnsTrue())
    {
        fscanf (stdin, "%" SCNd64, &data);
    }
    if(globalReturnsTrue())
    {
        if(data < 0)
        {
            int64_t result = data * 2;
            printLongLongLine(result);
        }
    }
}"""


def line_bot(fn):
    """A fake model that finds the line containing a pattern in the numbered prompt."""
    def answer(messages):
        for l in messages[-1]["content"].splitlines():
            if "|" in l and fn(l):
                return f"<line>{l.split('|')[0].strip()}</line>"
        return "no idea"
    return answer


class TestParsers(unittest.TestCase):
    def test_labels(self):
        L = ["Fake", "Real"]
        self.assertEqual(parse_label("<label>Real</label>", L), "Real")
        self.assertEqual(parse_label("Label: fake", L), "Fake")
        self.assertEqual(parse_label("I think it is real.", L), "Real")
        self.assertIsNone(parse_label("Could be fake or real.", L))
        self.assertIsNone(parse_label(None, L))
        V = ["Vulnerable", "Not vulnerable"]
        self.assertEqual(parse_label("<label>Not vulnerable</label>", V), "Not vulnerable")
        self.assertEqual(parse_label("<label>Not vulnerable</label>", list(reversed(V))), "Not vulnerable")

    def test_vuln_parser_is_strict(self):
        t = VulnClassification(transforms=[])
        self.assertEqual(t.parse("<label>Not vulnerable</label>"), "Not vulnerable")
        self.assertEqual(t.parse("<label> vulnerable </label>"), "Vulnerable")
        self.assertIsNone(t.parse("It is vulnerable."))
        self.assertEqual(t.truth(1), {"Vulnerable"})
        self.assertEqual(t.truth("not vulnerable"), {"Not vulnerable"})
        with self.assertRaises(ValueError):
            t.truth("maybe")

    def test_lines(self):
        self.assertEqual(parse_line("<line>13</line>"), 13)
        self.assertEqual(parse_line("The bug is on line 7 because ..."), 7)
        self.assertEqual(parse_line(" 4 "), 4)
        self.assertIsNone(parse_line("I count 3 problems"))
        self.assertIsNone(parse_line(""))
        self.assertIsNone(parse_line("<10>N"))                     # strict by default (paper)
        self.assertEqual(parse_line("<10>N", lenient=True), 10)
        self.assertEqual(parse_line("10N", lenient=True), 10)
        self.assertIsNone(parse_line("I count 3 problems", lenient=True))
        self.assertEqual(BugLocalization(lenient=True).parse("<8>N</line>"), 8)


class TestTasks(unittest.TestCase):
    def test_versions_and_messages(self):
        t = BugLocalization()
        self.assertEqual(t.versions[0], "original")
        self.assertEqual(len(t.versions), 9)
        m = t.messages(FUNC)
        self.assertEqual(m[0]["role"], "system")
        self.assertIn(numbered(FUNC), m[1]["content"])
        self.assertEqual(list(t.candidates(FUNC)), list(range(1, 18)))
        self.assertEqual(t.truth([7, 13]), {7, 13})

    def test_localization_alignment(self):
        t = BugLocalization()
        vs = t.variants(FUNC)
        dead = vs[t.versions.index("dead_code_insertion")]
        k = t.versions.index("dead_code_insertion")
        n = next(j for j, l in enumerate(dead.splitlines(), 1) if "data * 2" in l)
        self.assertEqual(t.align(FUNC, dead, n, k), 13)
        self.assertIsNone(t.align(FUNC, FUNC, 99, 0))
        self.assertEqual(t.align(FUNC, FUNC, 11, 0), 11)

    def test_text_task_needs_rewriter(self):
        with self.assertRaises(ValueError):
            TextClassification(["Fake", "Real"], NEWS_PROMPT)
        with self.assertRaises(ValueError):
            TextClassification(["Fake", "Real"], "no placeholder", transforms=[])


class TestPCS(unittest.TestCase):
    def test_motivating_example_shape(self):
        """A model that always says the sign check on the original but the multiplication on rewrites."""
        calls = []

        def model(messages):
            calls.append(1)
            text = messages[-1]["content"]
            pick = "data < 0" if "fscanf (stdin" in text and "var" not in text and "tmp_flag" not in text else "* 2"
            return line_bot(lambda l: pick in l)(messages)

        p = PCS(BugLocalization(), FunctionBackend(model, "m"))
        r = p.predict(FUNC)
        self.assertEqual(len(calls), 9)                     # K + 1 queries, unchanged variants included
        self.assertEqual(r.prediction, 11)
        self.assertLess(r.confidence, 1.0)
        self.assertGreater(r.scores.get(13, 0), 0)
        self.assertEqual(set(r.answers["m"]), set(p.task.versions))

    def test_text_end_to_end_and_calibration(self):
        rewriter = FunctionBackend(lambda m: "new text: " + m[0]["content"].split("Original Text:\n")[1].upper(), "rw")
        # a model that says Fake when the text mentions aliens, but is fooled by upper case on rewrites
        model = FunctionBackend(lambda m: "<label>Fake</label>" if "aliens" in m[-1]["content"] else
                                "<label>Real</label>", "llm")
        task = TextClassification(["Fake", "Real"], NEWS_PROMPT, rewriter=rewriter)
        p = PCS(task, model)
        r = p.predict("aliens landed")
        self.assertEqual((r.prediction, r.confidence), ("Fake", 0.25))
        self.assertAlmostEqual(r.scores["Real"], 0.75)
        xs = ["aliens landed", "rain today", "aliens again", "sun today"] * 5
        golds = ["Fake", "Real", "Real", "Real"] * 5
        W = p.calibrate(xs, golds)
        self.assertAlmostEqual(W.w.sum(), 1.0)
        self.assertEqual(W.meta["cal_accuracy"]["llm"], 0.75)
        self.assertIs(p.weights, W)

    def test_several_models(self):
        rewriter = FunctionBackend(lambda m: "new text: " + m[0]["content"].split("Original Text:\n")[1], "rw")
        a = FunctionBackend(lambda m: "<label>Fake</label>", "a")
        b = FunctionBackend(lambda m: "<label>Real</label>", "b")
        task = TextClassification(["Fake", "Real"], NEWS_PROMPT, rewriter=rewriter)
        p = PCS(task, [a, b], weights=Weights(task.versions, [0.25] * 4, ["a", "b"], [0.6, 0.4],
                                              {"cal_accuracy": {"a": 0.5, "b": 0.9}}))
        r = p.predict("x")
        self.assertEqual(r.prediction, "Real")              # tie broken by calibration accuracy
        self.assertAlmostEqual(r.confidence, 0.4)
        W = p.calibrate(["x", "y"] * 10, ["Real", "Real"] * 10)
        self.assertGreater(W.v[1], W.v[0])

    def test_weight_checks(self):
        task = VulnClassification()
        m = FunctionBackend(lambda msg: "<label>Vulnerable</label>", "m")
        with self.assertRaises(ValueError):
            PCS(task, m, weights=Weights.uniform(["original", "x"]))
        with self.assertRaises(ValueError):
            PCS(task, [m, FunctionBackend(lambda msg: "", "m")])


@unittest.skipUnless((REPO / "pcs_experiment/juliet_locate_cwe/cases.parquet").exists()
                     and Path("/local/data/anik104/api_runs/unified/haiku.jsonl").exists(), "paper data not available")
class TestReplayParity(unittest.TestCase):
    """Replaying recorded Haiku replies through PCS(...) reproduces the paper's answers and equal-weight scores."""

    def test_localization_replay(self):
        import pandas as pd
        sys.path.insert(0, str(REPO / "annotator_v2/scripts"))
        from replay import ReplayBackend, collect_items, loc_replies
        from pcs_annotator.transforms import lines_of
        d = pd.read_parquet(REPO / "pcs_experiment/juliet_locate_cwe/cases.parquet")
        mrs = [json.loads(m) for m in d.mrs]
        num = lambda c: "\n".join(f"{n}| {l}" for n, l in enumerate(lines_of(c), 1))
        from pcs_annotator.tasks import LOC_PROMPT
        prompt_of = lambda i, v: LOC_PROMPT.format(code=num(d.input[i] if v == "original" else mrs[i][v]))
        task = BugLocalization(braces_first=False)
        rep = ReplayBackend("haiku", loc_replies("haiku", prompt_of, task.versions))
        p = PCS(task, rep, workers=1)
        idx = np.flatnonzero((d.split == "test").to_numpy())[:60]
        cs = collect_items(p, idx, [CodeInput(d.input[i], int(i)) for i in idx])
        ok = sum(r is not None for c in cs for r in c.answers["haiku"])
        self.assertGreater(ok, 0.9 * 60 * 9)
        for c in cs:                                         # equal weights: confidence = share agreeing with a_0
            a = c.answers["haiku"]
            conf = p.score(c).confidence
            self.assertAlmostEqual(conf, 0 if a[0] is None else sum(x == a[0] for x in a) / 9)


if __name__ == "__main__":
    unittest.main()
