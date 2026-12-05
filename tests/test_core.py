import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pcs_annotator.core import (Weights, agreement, calibration_rows, fit_joint, fit_single, joint_ls, majority,
                                multi_predict, multi_scores, predict, score, scores, simplex_ls)


class TestEngine(unittest.TestCase):
    def test_paper_text_example(self):          # Sec. 4.3: fake, fake, fake, real with equal weights
        s = scores(["fake", "fake", "fake", "real"], [0.25] * 4)
        self.assertAlmostEqual(s["fake"], 0.75)
        self.assertAlmostEqual(s["real"], 0.25)
        self.assertEqual(predict(["fake", "fake", "fake", "real"], [0.25] * 4), ("fake", 0.75))

    def test_paper_multi_example(self):         # Sec. 4.4: 0.6 * 0.75 + 0.4 * 0.5 = 0.65
        a = [["fake", "fake", "fake", "real"], ["fake", "real", "fake", "real"]]
        self.assertAlmostEqual(multi_scores(a, [0.25] * 4, [0.6, 0.4])["fake"], 0.65)
        self.assertEqual(multi_predict(a, [0.25] * 4, [0.6, 0.4])[0], "fake")

    def test_missing_votes_are_dropped(self):
        s = scores([3, None, 3, 5], [0.4, 0.3, 0.2, 0.1])
        self.assertAlmostEqual(s[3], 0.6)
        self.assertAlmostEqual(s[5], 0.1)
        self.assertAlmostEqual(sum(s.values()), 0.7)    # the missing version's 0.3 goes nowhere

    def test_missing_original_gives_zero(self):
        self.assertEqual(predict([None, 1, 1, 1], [0.25] * 4), (None, 0.0))
        self.assertEqual(score([1, 1], [0.5, 0.5], None), 0.0)

    def test_line_example(self):                # Sec. 4.3: weight 0.7 on line 12
        s = scores([12, 12, 7, 12, None], [0.3, 0.2, 0.3, 0.2, 0.0])
        self.assertAlmostEqual(s[12], 0.7)

    def test_weight_validation(self):
        with self.assertRaises(ValueError):
            scores(["a", "b"], [0.5, 0.6])
        with self.assertRaises(ValueError):
            scores(["a", "b"], [1.0])
        with self.assertRaises(ValueError):
            scores(["a", "b"], [1.5, -0.5])

    def test_majority_and_ties(self):
        self.assertEqual(majority(["a", "a", "b"]), "a")
        self.assertEqual(majority(["a", "b"], tie_rank=[0.6, 0.8]), "b")
        self.assertEqual(majority(["a", "b"], tie_rank=[0.8, 0.6]), "a")
        self.assertEqual(majority(["a", "b"]), "a")                     # equal ranks: first model
        self.assertEqual(majority([None, "b", None]), "b")
        self.assertIsNone(majority([None, None]))
        self.assertEqual(multi_predict([[None, 1], [None, 1]], [0.5, 0.5], [0.5, 0.5]), (None, 0.0))

    def test_calibration_rows(self):
        X, t = calibration_rows([2, 2, None, 0], candidates=range(4), truth={2, 3})
        np.testing.assert_array_equal(X, [[0, 0, 0, 1], [0, 0, 0, 0], [1, 1, 0, 0], [0, 0, 0, 0]])
        np.testing.assert_array_equal(t, [0, 0, 1, 1])
        np.testing.assert_array_equal(agreement([2, 2, None, 0], 2), [1, 1, 0, 0])
        np.testing.assert_array_equal(agreement([2, 2], None), [0, 0])


class TestWeights(unittest.TestCase):
    def test_simplex_constraints(self):
        rng = np.random.default_rng(0)
        F = (rng.random((300, 5)) < 0.5).astype(float)
        y = (rng.random(300) < 0.5).astype(float)
        w = simplex_ls(F, y)
        self.assertTrue((w >= 0).all())
        self.assertAlmostEqual(w.sum(), 1.0)

    def test_simplex_finds_informative_version(self):
        rng = np.random.default_rng(1)
        y = (rng.random(2000) < 0.5).astype(float)
        noise = (rng.random((2000, 3)) < 0.5).astype(float)
        F = np.column_stack([y, noise])                 # version 0 equals the truth, the others are noise
        w = simplex_ls(F, y)
        self.assertGreater(w[0], 0.9)

    def test_uniform_and_json(self):
        W = Weights.uniform(["original", "m1", "m2", "m3"], models=["a", "b"])
        np.testing.assert_allclose(W.w, 0.25)
        np.testing.assert_allclose(W.v, 0.5)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "w.json"
            W.to_json(p)
            self.assertEqual(json.loads(p.read_text())["versions"][0], "original")
            W2 = Weights.from_json(p)
        np.testing.assert_allclose(W2.w, W.w)
        self.assertEqual(W2.models, ["a", "b"])

    def test_fit_single_and_joint(self):
        rng = np.random.default_rng(2)
        labels = ["fake", "real"]
        golds = rng.choice(labels, 200)
        flip = lambda g, p: g if rng.random() > p else ("real" if g == "fake" else "fake")
        ans = [[flip(g, 0.1), flip(g, 0.45), flip(g, 0.45)] for g in golds]
        W = fit_single(["original", "m1", "m2"], ans, [labels] * 200, [{g} for g in golds])
        self.assertAlmostEqual(W.w.sum(), 1.0)
        self.assertEqual(int(np.argmax(W.w)), 0)
        ans2 = [[a, [flip(g, 0.5) for _ in range(3)]] for a, g in zip(ans, golds)]
        J = fit_joint(["original", "m1", "m2"], ["good", "random"], ans2, [labels] * 200, [{g} for g in golds])
        self.assertGreater(J.v[0], J.v[1])
        self.assertAlmostEqual(J.v.sum(), 1.0)

    def test_joint_ls_shapes(self):
        rng = np.random.default_rng(3)
        X = (rng.random((100, 2, 4)) < 0.5).astype(float)
        y = (rng.random(100) < 0.5).astype(float)
        w, v = joint_ls(X, y, n_starts=3)
        self.assertEqual(w.shape, (4,))
        self.assertEqual(v.shape, (2,))


if __name__ == "__main__":
    unittest.main()
