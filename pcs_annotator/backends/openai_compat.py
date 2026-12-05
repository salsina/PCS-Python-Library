"""Any OpenAI-compatible chat endpoint: OpenRouter, OpenAI, Groq, Together, a local vLLM or Ollama server."""
from __future__ import annotations

import os
import random
import time
from typing import Optional

import requests

from .base import Backend, Budget, FatalAPIError, Reply
from .cache import Cache

OPENROUTER = "https://openrouter.ai/api/v1"


class OpenAICompatible(Backend):
    """Chat completions over HTTP.

    model        provider model id, e.g. "anthropic/claude-haiku-5.5"
    base_url     endpoint root (".../v1"); defaults to OpenRouter
    api_key_env  name of the environment variable that holds the key (the key itself is never stored or cached)
    temperature  sampling temperature (paper: 1.0); None leaves it out, for models that do not accept it
    max_tokens   output limit (paper: 160 Haiku, 96 Qwen3.8, 32 DeepSeek)
    extra        extra request fields, e.g. {"reasoning": {"enabled": False}} on OpenRouter

    HTTP 401/402 stop the run (FatalAPIError); 400/403/404 are treated as a permanent refusal of this one prompt
    (e.g. a provider content filter) and return text None; other errors are retried with backoff."""

    def __init__(self, model: str, base_url: str = OPENROUTER, api_key_env: str = "OPENROUTER_API_KEY",
                 temperature: Optional[float] = 1.0, max_tokens: int = 32, extra: Optional[dict] = None,
                 timeout: float = 180, retries: int = 8, backoff: float = 1.0, cache: Optional[Cache] = None,
                 budget: Optional[Budget] = None, name: Optional[str] = None):
        super().__init__(cache, budget)
        self.model, self.base_url, self.api_key_env = model, base_url.rstrip("/"), api_key_env
        self.temperature, self.max_tokens, self.extra = temperature, max_tokens, dict(extra or {})
        self.timeout, self.retries, self.backoff = timeout, retries, backoff
        self.name = name or model
        self._session = requests.Session()

    def key(self) -> dict:
        return {"backend": "openai_compat", "base_url": self.base_url, "model": self.model,
                "temperature": self.temperature, "max_tokens": self.max_tokens, "extra": self.extra}

    def body(self, messages: list[dict]) -> dict:
        b = {"model": self.model, "messages": messages, "max_tokens": self.max_tokens, **self.extra}
        if "openrouter.ai" in self.base_url:
            b.setdefault("usage", {"include": True})          # OpenRouter reports the cost of each call
        if self.temperature is not None:
            b["temperature"] = self.temperature
        return b

    def _call(self, messages):
        key = os.environ.get(self.api_key_env)
        if not key:
            raise FatalAPIError(f"environment variable {self.api_key_env} is not set")
        last = None
        for attempt in range(self.retries):
            try:
                r = self._session.post(f"{self.base_url}/chat/completions", json=self.body(messages),
                                       headers={"Authorization": f"Bearer {key}"}, timeout=self.timeout)
                if r.status_code == 200:
                    j = r.json()
                    if j.get("choices"):
                        c = j["choices"][0]
                        return Reply((c.get("message") or {}).get("content") or "",
                                     float((j.get("usage") or {}).get("cost") or 0.0), False, c.get("finish_reason"))
                    last = f"no choices: {str(j)[:200]}"
                elif r.status_code in (401, 402):
                    raise FatalAPIError(f"HTTP {r.status_code}: {r.text[:300]}")
                elif r.status_code in (400, 403, 404):
                    return Reply(None, 0.0, False, None, "refused")
                else:
                    last = f"HTTP {r.status_code}"
            except requests.RequestException as e:
                last = type(e).__name__
            time.sleep(self.backoff * (min(60, 2 ** attempt) + random.random()))
        return Reply(None, 0.0, False, None, f"failed after {self.retries} attempts: {last}")
