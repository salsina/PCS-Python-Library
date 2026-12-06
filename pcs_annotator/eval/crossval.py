"""Out-of-fold PCS and recalibration (paper Sec. 5.3: repeated stratified 5-fold x 10 for the text datasets)."""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from ..core.engine import agreement, calibration_rows
from ..core.weights import joint_ls, simplex_ls

FOLDS, REPEATS = 5, 10


def kfold_splits(y, folds: int = FOLDS, repeats: int = REPEATS, seed: int = 0) -> list:
    """(train, test) index pairs of repeated stratified k-fold (scikit-learn)."""
    from sklearn.model_selection import RepeatedStratifiedKFold
    y = np.asarray(y)
    return list(RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=seed).split(y, y))


def _rows(answers, cands, truths, idx):
    Xs, ts = zip(*(calibration_rows(answers[i], cands[i], truths[i]) for i in idx))
    return np.vstack(Xs), np.concatenate(ts)


def oof_single(answers: Sequence[Sequence], candidates, truths, splits, repeats: int = REPEATS,
               drop_one: bool = False) -> dict:
    """Out-of-fold single-model PCS: weights fitted on each training fold, confidence of the original answer on the
    test fold, averaged over the repeats. answers[i][k]: aligned answer of version k on input i.

    Returns pcs (n,), weights (mean over folds), and with drop_one also drop (V, n): PCS refitted without version k
    (row 0 unused)."""
    answers = [list(a) for a in answers]
    n, V = len(answers), len(answers[0])
    F = np.array([agreement(a, a[0]) for a in answers])
    pcs, drop, W = np.zeros(n), np.zeros((V, n)), []
    for tr, te in splits:
        X, t = _rows(answers, candidates, truths, tr)
        w = simplex_ls(X, t)
        W.append(w)
        pcs[te] += F[te] @ w / repeats
        if drop_one:
            for k in range(1, V):
                keep = [j for j in range(V) if j != k]
                drop[k, te] += F[te][:, keep] @ simplex_ls(X[:, keep], t) / repeats
    out = {"pcs": pcs, "weights": np.mean(W, 0), "F": F}
    if drop_one:
        out["drop"] = drop
    return out


def oof_joint(answers: Sequence[Sequence[Sequence]], predictions: Sequence, candidates, truths, splits,
              repeats: int = REPEATS) -> np.ndarray:
    """Out-of-fold several-model PCS of given combined predictions. answers[i][j][k]: model j, version k."""
    n = len(answers)
    L = len(answers[0])
    Xa = np.array([[agreement(answers[i][j], predictions[i]) for j in range(L)] for i in range(n)])
    p = np.zeros(n)
    for tr, te in splits:
        Xs, ts = [], []
        for i in tr:
            rows = [calibration_rows(answers[i][j], candidates[i], truths[i]) for j in range(L)]
            Xs.append(np.stack([r[0] for r in rows], 1))
            ts.append(rows[0][1])
        w, v = joint_ls(np.vstack(Xs), np.concatenate(ts))
        p[te] += np.einsum("nlm,l,m->n", Xa[te], v, w) / repeats
    return p


def recalibrate(splits, s, ok, repeats: int = REPEATS) -> tuple[np.ndarray, np.ndarray]:
    """Out-of-fold Platt scaling (slope >= 0, else the base rate) and isotonic regression, averaged over repeats."""
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    s, ok = np.asarray(s, float), np.asarray(ok, float)
    pl, iso = np.zeros(len(s)), np.zeros(len(s))
    for tr, te in splits:
        p = np.full(len(te), ok[tr].mean())
        if 0 < ok[tr].sum() < len(tr):
            lr = LogisticRegression(max_iter=2000).fit(s[tr][:, None], ok[tr])
            if lr.coef_[0, 0] >= 0:
                p = lr.predict_proba(s[te][:, None])[:, 1]
        pl[te] += p / repeats
        iso[te] += IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(s[tr], ok[tr]).predict(s[te]) / repeats
    return pl, iso
