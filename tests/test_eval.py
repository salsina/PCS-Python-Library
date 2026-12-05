import unittest

import numpy as np

from pcs_annotator.eval import (auroc, boot_sets, brier, bsd_messages, bsd_reflection, bsdetector, ece, kfold_splits,
                                oof_single, paired_auroc_diff, parse_top2, recalibrate, relative_improvement,
                                self_consistency, selfcheck_unigram, spuq, spuq_messages, top2_confidence,
                                vuln_top2_confidence)
from pcs_annotator.eval.baselines import PROMPT_SETS, label_guess, line_guess, vuln_guess


class TestMetrics(unittest.TestCase):
    def test_auroc(self):
        self.assertEqual(auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0)
        self.assertEqual(auroc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]), 0.0)
        self.assertEqual(auroc([0, 1], [0.5, 0.5]), 0.5)

    def test_ece_brier(self):
        self.assertAlmostEqual(ece([1.0, 1.0, 0.0, 0.0], [1, 1, 0, 0]), 0.0)
        self.assertAlmostEqual(ece([0.9, 0.9], [0, 0]), 0.9)
        self.assertAlmostEqual(brier([0.5, 0.5], [0, 1]), 0.25)

    def test_relative_improvement(self):
        self.assertAlmostEqual(relative_improvement([0.6, 0.55], [0.5, 0.5]), 0.15)

    def test_bootstrap(self):
        rng = np.random.default_rng(0)
        y = (rng.random(400) < 0.6).astype(float)
        good = y + rng.normal(0, 0.5, 400)
        bad = rng.random(400)
        r = paired_auroc_diff(y, good, bad, n=300)
        self.assertTrue(r["significant"])
        self.assertGreater(r["lo"], 0)
        groups = np.repeat(np.arange(100), 4)
        sets = boot_sets(groups, n=5)
        self.assertTrue(all(len(s) == 400 for s in sets))          # whole groups of 4 are resampled


class TestCrossval(unittest.TestCase):
    def test_oof_and_recalibration(self):
        rng = np.random.default_rng(1)
        y = rng.choice(["a", "b"], 200)
        flip = lambda g, p: g if rng.random() > p else ("b" if g == "a" else "a")
        answers = [[flip(g, 0.2), flip(g, 0.3), flip(g, 0.5)] for g in y]
        splits = kfold_splits(y, folds=5, repeats=2, seed=0)
        r = oof_single(answers, [["a", "b"]] * 200, [{g} for g in y], splits, repeats=2, drop_one=True)
        self.assertEqual(r["pcs"].shape, (200,))
        self.assertEqual(r["drop"].shape, (3, 200))
        self.assertAlmostEqual(r["weights"].sum(), 1.0)
        ok = np.array([a[0] == g for a, g in zip(answers, y)], float)
        pl, iso = recalibrate(splits, r["pcs"], ok, repeats=2)
        self.assertTrue(((pl >= 0) & (pl <= 1)).all() and ((iso >= 0) & (iso <= 1)).all())
        self.assertLess(ece(pl, ok), ece(r["pcs"], ok) + 0.05)


class TestBaselines(unittest.TestCase):
    def test_self_consistency_and_spuq(self):
        self.assertAlmostEqual(self_consistency(["a", "a", "b", "a", None]), 0.5)
        self.assertEqual(self_consistency([None, "a"]), 0.0)
        self.assertAlmostEqual(spuq(["a", "b", "a", None], "a"), 0.5)
        self.assertEqual(spuq(["a"], None), 0.0)

    def test_spuq_messages(self):
        P = PROMPT_SETS["vulnerability"]
        m = spuq_messages("Q", "SYS", P["paraphrases"], P["systems"], {"code": "int f();"})
        self.assertEqual(sorted(m), ["dummy1", "dummy2", "para1", "para2", "para3", "sys1", "sys2"])
        self.assertIn("int f();", m["para1"][-1]["content"])
        self.assertEqual(m["sys1"][0]["content"], P["systems"][0])
        self.assertEqual(m["dummy1"][-1]["content"], "... Q")

    def test_bsdetector(self):
        self.assertEqual(bsd_reflection("explanation: fine, answer: A"), 1.0)
        self.assertEqual(bsd_reflection("answer: (B)"), 0.0)
        self.assertEqual(bsd_reflection("I am not sure"), 0.5)
        self.assertAlmostEqual(bsdetector(1.0, ["answer: A", "answer: B"]), 0.85)
        self.assertEqual(bsdetector(1.0, ["answer: A"], prediction_valid=False), 0.0)
        self.assertEqual(set(bsd_messages("q?", "<line>3</line>")), {"bsd1", "bsd2"})

    def test_selfcheck(self):
        same = selfcheck_unigram(["<label>Real</label>"] * 4)[0]
        mixed = selfcheck_unigram(["<label>Real</label>", "<label>Fake</label>", "<label>Fake</label>"])[0]
        self.assertGreater(same, mixed)

    def test_verbal(self):
        d = parse_top2("G1: Real\nP1: 0.8\nG2: Fake\nP2: 0.2", label_guess(["Fake", "Real"]))
        self.assertAlmostEqual(top2_confidence(d, "Real"), 0.8)
        self.assertAlmostEqual(top2_confidence(d, "Fake"), 0.2)
        self.assertIsNone(top2_confidence({}, "Real"))
        d = parse_top2("G1: 13\nP1: 70\nG2: 11\nP2: 0.6", line_guess)
        self.assertAlmostEqual(top2_confidence(d, 11, normalise=False), 0.6)
        self.assertEqual(top2_confidence(d, 4, normalise=False), 0.0)
        d = parse_top2("G1: Not vulnerable\nP1: 0.7", vuln_guess)
        self.assertAlmostEqual(vuln_top2_confidence(d, "Vulnerable"), 0.3)
        self.assertAlmostEqual(vuln_top2_confidence(d, "Not vulnerable"), 0.7)


if __name__ == "__main__":
    unittest.main()
