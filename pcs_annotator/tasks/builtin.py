"""The three tasks of the paper (Table 4), with the prompts and answer parsers used in the experiments."""
from __future__ import annotations

import re
from typing import Any, Iterable, Optional, Sequence

from ..backends.base import Backend
from ..transforms.align import align_line, lines_of, numbered
from ..transforms.base import Transform
from ..transforms.code_c import code_of, code_transforms
from ..transforms.text import text_transforms
from .base import Answer, ClassificationTask, Task

# ---------------------------------------------------------------- text classification

NEWS_PROMPT = ("Analyze the news article and determine whether it is ‘Fake’ or ‘Real.’ Label the article using the "
               "tag format: <label>Fake</label> or <label>Real</label>.\nRespond only with the label.\n\nArticle:\n{text}")
SENTIMENT_PROMPT = ("Analyze the emotional tone of the text and categorize it as either ‘Positive’, ‘Negative’, or "
                    "‘Neutral’. Label the text using the tag format: <label>Positive</label> or <label>Negative</label> "
                    "or <label>Neutral</label>. Respond only with the label.\n\nText:\n{text}")


def parse_label(raw: Optional[str], labels: Sequence[str]) -> Optional[str]:
    """The label after '<label>' or 'label:' (the earliest one mentioned there, so 'Not vulnerable' is not read as
    'Vulnerable'); otherwise the only label word in the reply; otherwise None."""
    if not raw:
        return None
    low = raw.lower()
    for tag in ("<label>", "label:"):
        if tag in low:
            sec = low.split(tag, 1)[1]
            hit = [l for l in labels if l.lower() in sec]
            if hit:
                # earliest start wins; at the same start, the longer label ("not vulnerable" over "not")
                return min(hit, key=lambda l: (sec.index(l.lower()), -len(l)))
    hit = [l for l in labels if re.search(rf"\b{re.escape(l.lower())}\b", low)]
    return hit[0] if len(hit) == 1 else None


class TextClassification(ClassificationTask):
    """Label a text. ``prompt`` must contain {text} and ask for <label>...</label>.

    transforms: by default M1-M3 written by ``rewriter`` (recommended: GPT-6 Luna, see transforms.text.REWRITER_MODEL).
    mr_prompts: "default" (the paper's prompts) or "original" (the prompts of version 2.0.0)."""

    name = "text_classification"

    def __init__(self, labels: Sequence[str], prompt: str, rewriter: Optional[Backend] = None,
                 transforms: Optional[Sequence[Transform]] = None, system: Optional[str] = None,
                 mr_prompts: str = "default"):
        if transforms is None:
            if rewriter is None:
                raise ValueError("give a rewriter backend for M1-M3, or your own transforms")
            transforms = text_transforms(rewriter, prompts=mr_prompts)
        if "{text}" not in prompt:
            raise ValueError("the prompt must contain {text}")
        super().__init__(labels, transforms)
        self.prompt, self.system = prompt, system

    def messages(self, x: str) -> list[dict]:
        m = [{"role": "user", "content": self.prompt.format(text=x)}]
        return ([{"role": "system", "content": self.system}] if self.system else []) + m

    def parse(self, raw: Optional[str]) -> Answer:
        return parse_label(raw, self.labels)


# ---------------------------------------------------------------- vulnerability classification

VULN_SYSTEM = "You are a security expert who reviews C/C++ code for vulnerabilities."
VULN_PROMPT = ("Is the following C/C++ function vulnerable? Answer with exactly one label, <label>Vulnerable</label> or "
               "<label>Not vulnerable</label>, and nothing else.\n\n```c\n{code}\n```\n\n"
               "Answer with <label>Vulnerable</label> or <label>Not vulnerable</label> only.")
VULN_LABEL = re.compile(r"<label>\s*(vulnerable|not vulnerable)\s*</label>", re.I)
VULNERABLE, NOT_VULNERABLE = "Vulnerable", "Not vulnerable"


class VulnClassification(ClassificationTask):
    """Is a C/C++ function vulnerable? Answers 'Vulnerable' / 'Not vulnerable'; gold may be a label or a bool/0-1.

    The parser is strict, as in the experiments: only a complete <label>...</label> tag counts."""

    name = "vulnerability_classification"

    def __init__(self, transforms: Optional[Sequence[Transform]] = None, braces_first: bool = True, lang: str = "auto",
                 system: str = VULN_SYSTEM, prompt: str = VULN_PROMPT, assume_builtin_types: bool = False):
        super().__init__([VULNERABLE, NOT_VULNERABLE],
                         code_transforms(braces_first, lang, assume_builtin_types=assume_builtin_types)
                         if transforms is None else transforms)
        self.system, self.prompt = system, prompt

    def messages(self, x) -> list[dict]:
        return [{"role": "system", "content": self.system},
                {"role": "user", "content": self.prompt.format(code=code_of(x))}]

    def parse(self, raw: Optional[str]) -> Answer:
        m = VULN_LABEL.search(raw or "")
        if m is None:
            return None
        return VULNERABLE if m.group(1).lower() == "vulnerable" else NOT_VULNERABLE

    def truth(self, gold: Any) -> set:
        if isinstance(gold, str):
            g = gold.strip().lower()
            if g not in ("vulnerable", "not vulnerable"):
                raise ValueError(f"unknown vulnerability label {gold!r}")
            return {VULNERABLE if g == "vulnerable" else NOT_VULNERABLE}
        return {VULNERABLE if bool(gold) else NOT_VULNERABLE}


# ---------------------------------------------------------------- bug localization

LOC_SYSTEM = "You are a security expert who finds vulnerabilities in C/C++ code."
LOC_PROMPT = ("The following C function contains a security vulnerability. Its lines are numbered. Which single line "
              "contains the vulnerability? Answer with only the line number, in the form <line>N</line>.\n\n"
              "```c\n{code}\n```")


def parse_line(raw: Optional[str], lenient: bool = False) -> Optional[int]:
    """<line>N</line>, else 'line N' in prose, else a bare number; never just any number in an explanation.

    lenient=True also accepts a malformed tag such as '<10>N' (seen from small local models). It is off by default
    because the paper's results use the strict rule."""
    if not raw:
        return None
    m = (re.search(r"<line>\s*(\d+)", raw) or re.search(r"\blines?\s*(\d+)", raw, re.I)
         or re.fullmatch(r"\s*(\d+)\s*", raw))
    if m is None and lenient:
        m = re.search(r"<\s*(\d+)\s*>", raw) or re.match(r"\s*(\d+)", raw)
    return int(m.group(1)) if m else None


class BugLocalization(Task):
    """Which line of a C/C++ function holds the bug? Answers are 1-based line numbers of the original function's
    non-blank lines (as numbered in the prompt); a variant's answer is mapped back with the line alignment.

    gold: the bug line(s), 1-based; every annotated bug line counts as correct.
    braces_first: M5 adds braces before swapping (toolbox default); the localization study used False.
    lenient: also read malformed answers such as '<10>N' (off by default, as in the paper)."""

    name = "bug_localization"

    def __init__(self, transforms: Optional[Sequence[Transform]] = None, braces_first: bool = True, lang: str = "auto",
                 system: str = LOC_SYSTEM, prompt: str = LOC_PROMPT, lenient: bool = False,
                 assume_builtin_types: bool = False):
        super().__init__(code_transforms(braces_first, lang, assume_builtin_types=assume_builtin_types)
                         if transforms is None else transforms)
        self.system, self.prompt, self.lenient = system, prompt, lenient

    def messages(self, x) -> list[dict]:
        return [{"role": "system", "content": self.system},
                {"role": "user", "content": self.prompt.format(code=numbered(code_of(x)))}]

    def parse(self, raw: Optional[str]) -> Answer:
        return parse_line(raw, self.lenient)

    def align(self, x, x_k, answer: Answer, k: int) -> Answer:
        if answer is None:
            return None
        if k == 0:                                         # the original: only check the range
            return answer if 1 <= answer <= len(lines_of(code_of(x))) else None
        k = align_line(code_of(x), code_of(x_k), answer)
        return None if k is None else k + 1

    def candidates(self, x) -> Iterable[int]:
        return range(1, len(lines_of(code_of(x))) + 1)

    def truth(self, gold: Any) -> set:
        return {int(gold)} if isinstance(gold, int) else {int(g) for g in gold}
