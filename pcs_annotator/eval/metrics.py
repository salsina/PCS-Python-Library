"""Confidence metrics and paired bootstrap (paper Sec. 5.7). Requires numpy/scipy only."""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from scipy.stats import rankdata


def auroc(y, s) -> float:
    """AUROC of score s for binary labels y (1 = prediction correct); Mann-Whitney, ties count one half."""
    y, s = np.asarray(y, float), np.asarray(s, float)
    r = rankdata(s)
    n1 = y.sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def ece(p, y, bins: int = 10) -> float:
    """Expected calibration error with equal-width bins."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    b = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(y[b == k].mean() - p[b == k].mean()) * (b == k).mean() for k in range(bins) if (b == k).any()))


def brier(p, y) -> float:
    p, y = np.asarray(p, float), np.asarray(y, float)
    return float(np.mean((p - y) ** 2))


def relative_improvement(a: Sequence[float], b: Sequence[float]) -> float:
    """Mean of (a_i - b_i) / b_i: the paper's average relative AUROC improvement."""
    return float(np.mean([x / z - 1 for x, z in zip(a, b)]))


def boot_sets(groups, n: int = 2000, seed: int = 0) -> list[np.ndarray]:
    """Index sets for a cluster bootstrap: resample whole groups (items, leakage groups, Juliet families)."""
    import pandas as pd
    ids = pd.factorize(np.asarray(groups))[0]
    mem = [np.flatnonzero(ids == g) for g in range(ids.max() + 1)]
    rng = np.random.default_rng(seed)
    return [np.concatenate([mem[g] for g in rng.integers(0, len(mem), len(mem))]) for _ in range(n)]


def paired_auroc_diff(y, a, b, boot: Optional[list] = None, groups=None, n: int = 2000, seed: int = 0) -> dict:
    """AUROC(a) - AUROC(b) with a 95% percentile interval from paired bootstrap resamples.

    Resamples in which y has a single class are skipped. ``significant`` is True if the interval excludes zero."""
    y, a, b = np.asarray(y, float), np.asarray(a, float), np.asarray(b, float)
    if boot is None:
        boot = boot_sets(np.arange(len(y)) if groups is None else groups, n, seed)
    boot = [s for s in boot if 0 < y[s].sum() < len(s)]
    d = [auroc(y[s], a[s]) - auroc(y[s], b[s]) for s in boot]
    lo, hi = np.percentile(d, [2.5, 97.5])
    diff = auroc(y, a) - auroc(y, b)
    return {"diff": diff, "lo": float(lo), "hi": float(hi), "significant": bool(lo > 0 or hi < 0)}


def fmt_diff(r: dict) -> str:
    return f"{r['diff']:+.3f} ({r['lo']:+.3f} to {r['hi']:+.3f}){'*' if r['significant'] else ''}"
