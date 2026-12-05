"""Version and model weights (paper Sec. 4.6, Eqs. 4-5).

Uniform weights are the default: RQ4 shows they match or beat fitted weights. Fitted weights minimise the squared error
between PCS(y | x) and 1[y correct] over all (input, candidate) calibration rows, subject to w >= 0, sum(w) = 1
(and likewise for the model weights v).

Two implementation details that the paper does not state, kept identical to the experiments:
  * a small ridge term RIDGE * |w - 1/K|^2 pulls the solution towards equal weights, so it is unique;
  * the joint (several-model) fit alternates exact solves for w and v from N_STARTS starting points
    (the first is equal model weights, the rest Dirichlet draws with seed SEED) and keeps the best fit.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
from scipy.optimize import minimize

from .engine import calibration_rows

RIDGE = 1e-4
N_STARTS = 20
SEED = 42


# ---------------------------------------------------------------- solvers

def simplex_ls(F: np.ndarray, y: np.ndarray, ridge: float = RIDGE) -> np.ndarray:
    """argmin_w mean((F w - y)^2) + ridge * |w - 1/k|^2   s.t. w >= 0, sum(w) = 1."""
    F, y = np.asarray(F, float), np.asarray(y, float)
    k = F.shape[1]
    A, b = F.T @ F / len(y), F.T @ y / len(y)
    u = np.full(k, 1 / k)
    res = minimize(lambda w: w @ A @ w - 2 * b @ w + ridge * ((w - u) ** 2).sum(),
                   u, jac=lambda w: 2 * (A @ w - b) + 2 * ridge * (w - u),
                   bounds=[(0, 1)] * k, constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
                   method="SLSQP", options={"ftol": 1e-14, "maxiter": 500})
    w = np.clip(res.x, 0, None)
    return w / w.sum()


def _joint_loss(X, y, w, a, ridge):
    s = np.einsum("nlm,l,m->n", X, a, w)
    L, M = X.shape[1:]
    return ((s - y) ** 2).mean() + ridge * (((w - 1 / M) ** 2).sum() + ((a - 1 / L) ** 2).sum())


def joint_ls(X: np.ndarray, y: np.ndarray, ridge: float = RIDGE, n_starts: int = N_STARTS,
             seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """Shared version weights w and model weights v. X: rows x models x versions. Returns (w, v)."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    L, M = X.shape[1:]
    rng = np.random.default_rng(seed)
    starts = [np.full(L, 1 / L)] + [rng.dirichlet(np.ones(L)) for _ in range(n_starts - 1)]
    best = None
    for a in starts:
        prev = np.inf
        for _ in range(200):
            w = simplex_ls(np.einsum("nlm,l->nm", X, a), y, ridge)
            a = simplex_ls(np.einsum("nlm,m->nl", X, w), y, ridge)
            loss = _joint_loss(X, y, w, a, ridge)
            if prev - loss < 1e-12:
                break
            prev = loss
        if best is None or loss < best[0] - 1e-12:
            best = (loss, w, a)
    return best[1], best[2]


# ---------------------------------------------------------------- weights object

@dataclass
class Weights:
    """Version weights w (one per version, original first) and, for several models, model weights v."""
    versions: list[str]
    w: np.ndarray
    models: Optional[list[str]] = None
    v: Optional[np.ndarray] = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.w = np.asarray(self.w, float)
        if self.v is not None:
            self.v = np.asarray(self.v, float)

    @classmethod
    def uniform(cls, versions: Sequence[str], models: Optional[Sequence[str]] = None) -> "Weights":
        K = len(versions)
        v = None if models is None else np.full(len(models), 1 / len(models))
        return cls(list(versions), np.full(K, 1 / K), None if models is None else list(models), v,
                   {"fit": "uniform"})

    def to_json(self, path) -> None:
        d = {"versions": self.versions, "w": self.w.tolist(), "models": self.models,
             "v": None if self.v is None else self.v.tolist(), "meta": self.meta}
        Path(path).write_text(json.dumps(d, indent=2))

    @classmethod
    def from_json(cls, path) -> "Weights":
        d = json.loads(Path(path).read_text())
        return cls(d["versions"], d["w"], d.get("models"), d.get("v"), d.get("meta", {}))


def fit_single(versions: Sequence[str], answers, candidates, truth, ridge: float = RIDGE) -> Weights:
    """Fit version weights for one model.

    answers[i]: aligned answers of calibration input i (one per version, original first);
    candidates[i]: its candidate answers (labels, or the lines of the original function);
    truth[i]: the correct answer(s)."""
    Xs, ts = zip(*(calibration_rows(a, c, t) for a, c, t in zip(answers, candidates, truth)))
    w = simplex_ls(np.vstack(Xs), np.concatenate(ts), ridge)
    return Weights(list(versions), w, meta={"fit": "single", "ridge": ridge, "n_inputs": len(answers)})


def fit_joint(versions: Sequence[str], models: Sequence[str], answers, candidates, truth,
              ridge: float = RIDGE, n_starts: int = N_STARTS, seed: int = SEED) -> Weights:
    """Fit shared version weights and model weights. answers[i][j]: answers of model j on calibration input i."""
    Xs, ts = [], []
    for per_model, c, t in zip(answers, candidates, truth):
        c = list(c)
        rows = [calibration_rows(a, c, t) for a in per_model]
        Xs.append(np.stack([r[0] for r in rows], 1))
        ts.append(rows[0][1])
    w, v = joint_ls(np.vstack(Xs), np.concatenate(ts), ridge, n_starts, seed)
    return Weights(list(versions), w, list(models), v,
                   {"fit": "joint", "ridge": ridge, "n_starts": n_starts, "seed": seed, "n_inputs": len(answers)})
