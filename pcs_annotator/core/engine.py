"""PCS scoring (paper Sec. 4.3-4.4, Eqs. 1-3).

Answers are any hashable values (a label, a line index, ...), already aligned to the output space of the original
input. ``None`` marks an answer that could not be parsed or aligned: it votes for no candidate, and its weight is not
passed on to the other candidates.

Single model, one input with versions k = 0..K (k = 0 is the original):
    PCS(y | x) = sum_k w_k * 1[a_k == y]                     (Eq. 1)
    prediction = a_0,  confidence = PCS(a_0 | x)             (Eq. 2; confidence 0 if a_0 is None)

Several models j = 1..N with model weights v:
    PCS(y | x) = sum_j v_j * PCS_j(y | x)                    (Eq. 3)
    prediction = majority of the models' original answers, ties broken by calibration accuracy.
"""
from __future__ import annotations

from collections import Counter
from typing import Hashable, Iterable, Optional, Sequence

import numpy as np

Answer = Optional[Hashable]


def _check_weights(w: Sequence[float], n: int, what: str) -> np.ndarray:
    w = np.asarray(w, dtype=float)
    if w.shape != (n,):
        raise ValueError(f"expected {n} {what} weights, got shape {w.shape}")
    if (w < 0).any() or not np.isclose(w.sum(), 1.0):
        raise ValueError(f"{what} weights must be non-negative and sum to 1, got {w}")
    return w


# ---------------------------------------------------------------- single model

def scores(answers: Sequence[Answer], w: Sequence[float]) -> dict:
    """Eq. 1 for every candidate that received a vote. Candidates without votes score 0 and are left out."""
    w = _check_weights(w, len(answers), "version")
    out: dict = {}
    for a, wk in zip(answers, w):
        if a is not None:
            out[a] = out.get(a, 0.0) + float(wk)
    return out


def score(answers: Sequence[Answer], w: Sequence[float], candidate: Answer) -> float:
    """Eq. 1 for one candidate."""
    if candidate is None:
        return 0.0
    return scores(answers, w).get(candidate, 0.0)


def predict(answers: Sequence[Answer], w: Sequence[float]) -> tuple[Answer, float]:
    """Eq. 2: the original answer and its confidence (0 when the original answer is missing)."""
    return answers[0], score(answers, w, answers[0])


# ---------------------------------------------------------------- several models

def majority(originals: Sequence[Answer], tie_rank: Optional[Sequence[float]] = None) -> Answer:
    """Majority of the models' original answers (missing answers ignored).

    Ties go to the tied answer of the model with the highest ``tie_rank`` (calibration accuracy in the paper);
    among equal ranks, the first model wins. Returns None if no model gave an answer."""
    present = [a for a in originals if a is not None]
    if not present:
        return None
    counts = Counter(present)
    top = max(counts.values())
    tied = {a for a, c in counts.items() if c == top}
    rank = list(tie_rank) if tie_rank is not None else [0.0] * len(originals)
    best = max((k for k, a in enumerate(originals) if a in tied), key=lambda k: rank[k])
    return originals[best]


def multi_scores(answers: Sequence[Sequence[Answer]], w: Sequence[float], v: Sequence[float]) -> dict:
    """Eq. 3 for every candidate with a vote. answers[j][k]: model j, version k; w shared by all models."""
    v = _check_weights(v, len(answers), "model")
    out: dict = {}
    for row, vj in zip(answers, v):
        for c, s in scores(row, w).items():
            out[c] = out.get(c, 0.0) + float(vj) * s
    return out


def multi_predict(answers: Sequence[Sequence[Answer]], w: Sequence[float], v: Sequence[float],
                  tie_rank: Optional[Sequence[float]] = None) -> tuple[Answer, float]:
    """Prediction = majority of original answers; confidence = its Eq. 3 score (0 if no model answered)."""
    y = majority([row[0] for row in answers], tie_rank)
    return y, (0.0 if y is None else multi_scores(answers, w, v).get(y, 0.0))


# ---------------------------------------------------------------- calibration rows (Eq. 4)

def calibration_rows(answers: Sequence[Answer], candidates: Iterable[Answer], truth: Iterable[Answer]):
    """One row per candidate y: features 1[a_k == y] for every version k, target 1[y is correct].

    For classification the candidates are the labels; for localization every line of the original function,
    and every annotated bug line counts as correct."""
    truth = set(truth)
    cands = list(candidates)
    X = np.array([[float(a is not None and a == c) for a in answers] for c in cands], dtype=float)
    t = np.array([float(c in truth) for c in cands], dtype=float)
    return X.reshape(len(cands), len(answers)), t


def agreement(answers: Sequence[Answer], target: Answer) -> np.ndarray:
    """1[a_k == target] per version (all zeros if target is None): the features scored by Eq. 1 at test time."""
    return np.array([float(target is not None and a is not None and a == target) for a in answers])
