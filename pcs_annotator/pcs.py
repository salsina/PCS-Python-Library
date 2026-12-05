"""The PCS pipeline (paper Algorithm 1 and Sec. 4.4): collect one answer per version and model, then score.

Collecting is the expensive part (model calls, cached and resumable through the backend); scoring is a pure function
of the collected answers, so weights can be refitted or changed without new calls.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Optional, Sequence, Union

import numpy as np

from .backends.base import Backend
from .core import engine
from .core.result import Result
from .core.weights import Weights, fit_joint, fit_single
from .tasks.base import Task


@dataclass
class Collected:
    """Answers for one input: answers[model][k] aligned to the original (None = missing), raw[model][k] the reply."""
    answers: dict
    raw: dict


class PCS:
    """Perceived Confidence Scoring for one task and one or more models.

        pcs = PCS(task, models)              # equal weights: no labelled data needed
        r = pcs.predict(x)                   # r.prediction, r.confidence, r.scores, r.answers
        pcs.calibrate(xs, golds)             # optional: fit version (and model) weights on labelled data

    Each input costs K + 1 queries per model (sample 0 of every version). Variants identical to the original are
    still queried, so the weights keep their meaning."""

    def __init__(self, task: Task, models: Union[Backend, Sequence[Backend]], weights: Optional[Weights] = None,
                 workers: int = 8):
        self.task = task
        self.models = [models] if isinstance(models, Backend) else list(models)
        names = [m.name for m in self.models]
        if len(set(names)) != len(names):
            raise ValueError(f"model names must be unique: {names}")
        self.workers = workers
        self.weights = weights or Weights.uniform(task.versions, names if len(names) > 1 else None)
        self._check_weights(self.weights)

    @property
    def model_names(self) -> list[str]:
        return [m.name for m in self.models]

    def _check_weights(self, W: Weights) -> None:
        if list(W.versions) != self.task.versions:
            raise ValueError(f"weights are for versions {W.versions}, the task has {self.task.versions}")
        if len(self.models) > 1 and (W.models is None or list(W.models) != self.model_names):
            raise ValueError(f"weights are for models {W.models}, the pipeline has {self.model_names}")

    # ------------------------------------------------------------ collecting answers
    def collect(self, xs: Sequence[Any]) -> list[Collected]:
        """Build the variants, query every model on every version (sample 0) and align the answers."""
        with ThreadPoolExecutor(max(1, self.workers)) as ex:
            variants = list(ex.map(self.task.variants, xs))          # text relations may call the rewriter
        out = [Collected({}, {}) for _ in xs]
        for m in self.models:
            jobs = [(self.task.messages(v), 0) for vs in variants for v in vs]
            replies = m.complete_many(jobs, self.workers)
            V = len(self.task.versions)
            for i, (x, vs) in enumerate(zip(xs, variants)):
                rs = replies[i * V:(i + 1) * V]
                out[i].raw[m.name] = [r.text for r in rs]
                out[i].answers[m.name] = [self.task.align(x, vk, self.task.parse(r.text), k)
                                          for k, (vk, r) in enumerate(zip(vs, rs))]
        return out

    # ------------------------------------------------------------ scoring
    def score(self, c: Collected, weights: Optional[Weights] = None) -> Result:
        W = weights or self.weights
        names = self.model_names
        if len(names) == 1:
            a = c.answers[names[0]]
            y, conf = engine.predict(a, W.w)
            s = engine.scores(a, W.w)
        else:
            rows = [c.answers[n] for n in names]
            tie = W.meta.get("cal_accuracy")
            y, conf = engine.multi_predict(rows, W.w, W.v, None if tie is None else [tie[n] for n in names])
            s = engine.multi_scores(rows, W.w, W.v)
        versions = self.task.versions
        return Result(y, conf, s, {n: dict(zip(versions, c.answers[n])) for n in names},
                      {n: dict(zip(versions, c.raw[n])) for n in names})

    def predict(self, x: Any) -> Result:
        return self.score(self.collect([x])[0])

    def predict_many(self, xs: Sequence[Any]) -> list[Result]:
        return [self.score(c) for c in self.collect(xs)]

    # ------------------------------------------------------------ calibration (Eq. 4-5)
    def calibrate(self, xs: Sequence[Any], golds: Sequence[Any], collected: Optional[list[Collected]] = None,
                  set_weights: bool = True) -> Weights:
        """Fit weights on labelled inputs: version weights for one model; shared version weights plus model
        weights for several (alternating fit). Also stores each model's calibration accuracy, which breaks ties in
        the several-model majority vote. Pass ``collected`` to reuse answers already collected."""
        if len(xs) != len(golds):
            raise ValueError("xs and golds must have the same length")
        cs = collected if collected is not None else self.collect(xs)
        cands = [list(self.task.candidates(x)) for x in xs]
        truths = [self.task.truth(g) for g in golds]
        names = self.model_names
        acc = {n: float(np.mean([self.task.correct(c.answers[n][0], g) for c, g in zip(cs, golds)])) for n in names}
        if len(names) == 1:
            W = fit_single(self.task.versions, [c.answers[names[0]] for c in cs], cands, truths)
        else:
            W = fit_joint(self.task.versions, names, [[c.answers[n] for n in names] for c in cs], cands, truths)
        W.meta["cal_accuracy"] = acc
        if set_weights:
            self.weights = W
        return W
