"""A PCS task = the four task-specific components of the paper's Table 4.

    output space      candidates(x)
    transformations   transforms
    alignment         align(x, x_k, answer, k)   (identity for classification)
    ground truth      truth(gold)

plus how to ask the model (``messages``) and how to read its reply (``parse``). Everything else in PCS is shared.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Hashable, Iterable, Optional, Sequence

from ..transforms.base import Identity, Transform

Answer = Optional[Hashable]


class Task(ABC):
    name: str = "task"

    def __init__(self, transforms: Sequence[Transform]):
        names = [t.name for t in transforms]
        if len(set(names)) != len(names) or "original" in names:
            raise ValueError(f"transform names must be unique and not 'original': {names}")
        self.transforms = list(transforms)

    # ------------------------------------------------------------ versions
    @property
    def versions(self) -> list[str]:
        return ["original"] + [t.name for t in self.transforms]

    def variants(self, x: Any) -> list:
        """The original input followed by one variant per transform (same order as ``versions``)."""
        return [Identity().apply(x)] + [t.apply(x) for t in self.transforms]

    # ------------------------------------------------------------ querying
    @abstractmethod
    def messages(self, x: Any) -> list[dict]:
        """Chat messages for one version of the input."""

    @abstractmethod
    def parse(self, raw: str) -> Answer:
        """The answer in a raw reply, or None if it cannot be read."""

    # ------------------------------------------------------------ output space
    def align(self, x: Any, x_k: Any, answer: Answer, k: int) -> Answer:
        """Map an answer on version k (x_k; k = 0 is the original) into the output space of x (None if unmappable)."""
        return answer

    @abstractmethod
    def candidates(self, x: Any) -> Iterable[Answer]:
        """The candidate answers Y(x) for calibration rows."""

    def truth(self, gold: Any) -> set:
        """The correct answers for a gold annotation (a set: localization may have several bug lines)."""
        return {gold}

    def correct(self, answer: Answer, gold: Any) -> bool:
        return answer is not None and answer in self.truth(gold)


class ClassificationTask(Task):
    """Fixed label set; answers are labels; alignment is the identity."""

    def __init__(self, labels: Sequence[str], transforms: Sequence[Transform]):
        super().__init__(transforms)
        if len(set(labels)) != len(labels):
            raise ValueError(f"labels must be unique: {labels}")
        self.labels = list(labels)

    def candidates(self, x: Any) -> list[str]:
        return self.labels
