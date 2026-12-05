"""Line alignment for bug localization (paper Sec. 4.5).

A transformed function may insert, remove or move lines, so a line predicted on a variant is mapped to the most
similar line of the original: token similarity on the raw tokens and on tokens with identifiers abstracted (so
renaming does not hurt), minus a small penalty for a different relative position. Lines without any code token
(braces, a bare ';') are matched to an identical original line between their mapped neighbours. Lines below
MIN_SIM, or punctuation lines without a match, are unmappable (None).

Line lists are the non-blank lines of the code, as numbered in the prompt (``lines_of``); indices are 0-based.
"""
from __future__ import annotations

import difflib
import re
from typing import Optional

import numpy as np

MIN_SIM = 0.6
TOKEN = re.compile(r"[A-Za-z_]\w*|\d+|\S")
KEYWORDS = set("if else for while do return break continue switch case default sizeof struct union enum typedef "
               "const static unsigned signed int char short long float double void size_t NULL".split())


def lines_of(code: str) -> list[str]:
    """The non-blank lines of a function, right-stripped."""
    return [l.rstrip() for l in code.splitlines() if l.strip()]


def numbered(code: str) -> str:
    """The function with 1-based line numbers, as shown to the model."""
    return "\n".join(f"{n}| {l}" for n, l in enumerate(lines_of(code), 1))


def line_map(orig: list[str], new: list[str], min_sim: float = MIN_SIM) -> list[Optional[int]]:
    """For each line of a version, the index of the corresponding original line (None if unmappable)."""
    ident = lambda ts: [t if (t in KEYWORDS or not re.match(r"[A-Za-z_]", t)) else "ID" for t in ts]
    ot = [TOKEN.findall(l) for l in orig]
    oi = [ident(t) for t in ot]
    out: list[Optional[int]] = []
    for j, l in enumerate(new):
        nt = TOKEN.findall(l)
        if not any(re.match(r"\w", t) for t in nt):
            out.append(None)
            continue
        ni = ident(nt)
        sims = [0.5 * difflib.SequenceMatcher(None, a, nt, autojunk=False).ratio()
                + 0.5 * difflib.SequenceMatcher(None, b, ni, autojunk=False).ratio()
                - 0.1 * abs(i / len(orig) - j / len(new)) for i, (a, b) in enumerate(zip(ot, oi))]
        i = int(np.argmax(sims))
        out.append(i if sims[i] >= min_sim else None)
    code = [(j, i) for j, i in enumerate(out) if i is not None]
    pj, op = -1, -1
    for j, l in enumerate(new):
        if out[j] is None and l.strip():
            oq = min((b for a, b in code if a > j), default=len(orig))
            cand = [i for i in range(op + 1, oq) if orig[i].strip() == l.strip()]
            if cand:
                out[j] = min(cand, key=lambda i: abs((i - op) - (j - pj)))
        if out[j] is not None:
            pj, op = j, out[j]
    return out


def align_line(orig_code: str, new_code: str, line: Optional[int]) -> Optional[int]:
    """Map a 1-based line number predicted on ``new_code`` to a 0-based line index of ``orig_code``.

    Every variant goes through ``line_map``, even one identical to the original (as in the experiments);
    the original itself is not aligned (the task passes its answer through). Out-of-range lines -> None."""
    if line is None:
        return None
    orig, new = lines_of(orig_code), lines_of(new_code)
    if not 1 <= line <= len(new):
        return None
    return line_map(orig, new)[line - 1]
