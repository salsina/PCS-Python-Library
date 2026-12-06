"""Metamorphic relations: meaning-preserving rewrites of an input (paper Sec. 4.2)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class Transform(ABC):
    """One metamorphic relation T_k.

    ``apply`` returns the rewritten input. When the relation does not apply (e.g. branch swapping on a function
    without an ``else``), it returns the input unchanged; the unchanged version is still queried, so every input
    costs K + 1 queries and the version weights keep their meaning.

    Mapping answers on the variant back to the original (the alignment pi_k) is the task's job, because it depends
    on the output space (see ``Task.align``)."""

    name: str = "transform"

    @abstractmethod
    def apply(self, x: Any) -> Any:
        ...

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.name!r})"


class Identity(Transform):
    """T_0: the original input."""

    name = "original"

    def apply(self, x: Any) -> Any:
        return x
