from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class Result:
    """PCS output for one input.

    prediction: the answer on the original input (several models: their majority), None if unparseable.
    confidence: PCS score of the prediction (Eq. 2 / Eq. 3), 0 when the prediction is None.
    scores:     PCS score of every candidate that received a vote (Eq. 1 / Eq. 3).
    answers:    aligned answer per version, {model: {version: answer}}.
    raw:        raw model replies, {model: {version: text}} (optional).
    """
    prediction: Any
    confidence: float
    scores: dict
    answers: dict
    raw: Optional[dict] = field(default=None, repr=False)
