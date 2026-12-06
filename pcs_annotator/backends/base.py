"""Model access. PCS only needs generated text, so a backend is anything that turns chat messages into a reply."""
from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

from .cache import Cache


class BudgetExceeded(RuntimeError):
    """Raised before a new (uncached) call once the spending cap is reached."""


class FatalAPIError(RuntimeError):
    """Authentication or credit problem (HTTP 401/402): stop the run instead of retrying."""


@dataclass
class Reply:
    text: Optional[str]                # None if the call failed permanently (e.g. a provider content filter)
    cost: float = 0.0                  # USD reported by the provider (0 if unknown or cached)
    cached: bool = False
    finish: Optional[str] = None
    error: Optional[str] = None


class Budget:
    """Thread-safe spending cap in USD. A cap of None means no cap. Only uncached calls are charged."""

    def __init__(self, cap: Optional[float] = None):
        self.cap, self.spent, self._lock = cap, 0.0, threading.Lock()

    def check(self) -> None:
        with self._lock:
            if self.cap is not None and self.spent >= self.cap:
                raise BudgetExceeded(f"spending cap ${self.cap:.2f} reached (${self.spent:.4f} spent)")

    def add(self, cost: float) -> None:
        with self._lock:
            self.spent += cost or 0.0


class Backend(ABC):
    """A model behind a chat interface, with an optional reply cache and a spending cap.

    ``sample`` numbers repeated queries of the same messages (PCS uses sample 0 of every version; matched
    self-consistency adds samples 1..K). Cached replies are keyed by (backend key, messages, sample), so an
    interrupted run resumes without paying twice."""

    name: str = "backend"

    def __init__(self, cache: Optional[Cache] = None, budget: Optional[Budget] = None):
        self.cache = cache
        self.budget = budget or Budget(None)

    @abstractmethod
    def key(self) -> dict:
        """Everything that changes the reply distribution (model, temperature, output length, ...)."""

    @abstractmethod
    def _call(self, messages: list[dict]) -> Reply:
        ...

    def complete(self, messages: list[dict], sample: int = 0) -> Reply:
        if self.cache is not None:
            hit = self.cache.get(self.key(), messages, sample)
            if hit is not None:
                return Reply(hit["text"], 0.0, True, hit.get("finish"), hit.get("error"))
        self.budget.check()
        r = self._call(messages)
        self.budget.add(r.cost)
        if self.cache is not None and (r.text is not None or r.error == "refused"):
            self.cache.put(self.key(), messages, sample, {"text": r.text, "finish": r.finish, "error": r.error,
                                                          "cost": r.cost})
        return r

    def complete_many(self, jobs: Sequence[tuple[list[dict], int]], workers: int = 8,
                      progress: Optional[Callable[[int, int], None]] = None) -> list[Reply]:
        """Run (messages, sample) jobs in parallel; replies come back in job order."""
        out: list[Optional[Reply]] = [None] * len(jobs)
        done = [0]
        lock = threading.Lock()

        def run(i):
            out[i] = self.complete(*jobs[i])
            if progress:
                with lock:
                    done[0] += 1
                    progress(done[0], len(jobs))

        if workers <= 1:
            for i in range(len(jobs)):
                run(i)
        else:
            with ThreadPoolExecutor(workers) as ex:
                list(ex.map(run, range(len(jobs))))      # re-raises BudgetExceeded / FatalAPIError
        return out


class FunctionBackend(Backend):
    """Wraps a Python function messages -> text. For tests, local models, or replaying saved answers."""

    def __init__(self, fn: Callable[[list[dict]], Optional[str]], name: str = "function",
                 cache: Optional[Cache] = None, budget: Optional[Budget] = None):
        super().__init__(cache, budget)
        self.fn, self.name = fn, name

    def key(self) -> dict:
        return {"backend": "function", "name": self.name}

    def _call(self, messages):
        return Reply(self.fn(messages))
