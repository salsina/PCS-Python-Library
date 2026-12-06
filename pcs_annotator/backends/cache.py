"""SQLite reply cache: every reply is stored as soon as it arrives, so runs can stop and resume at any point."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from pathlib import Path
from typing import Optional


def cache_key(backend_key: dict, messages: list[dict], sample: int) -> str:
    blob = json.dumps({"b": backend_key, "m": messages, "s": sample}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()


class Cache:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("CREATE TABLE IF NOT EXISTS replies (k TEXT PRIMARY KEY, v TEXT NOT NULL)")
        self._db.commit()

    def get(self, backend_key: dict, messages: list[dict], sample: int) -> Optional[dict]:
        with self._lock:
            row = self._db.execute("SELECT v FROM replies WHERE k = ?",
                                   (cache_key(backend_key, messages, sample),)).fetchone()
        return None if row is None else json.loads(row[0])

    def put(self, backend_key: dict, messages: list[dict], sample: int, value: dict) -> None:
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO replies VALUES (?, ?)",
                             (cache_key(backend_key, messages, sample), json.dumps(value, ensure_ascii=False)))
            self._db.commit()

    def __len__(self) -> int:
        with self._lock:
            return self._db.execute("SELECT COUNT(*) FROM replies").fetchone()[0]

    def close(self) -> None:
        with self._lock:
            self._db.close()
