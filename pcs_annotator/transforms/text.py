"""Linguistic metamorphic relations M1-M3 (paper Sec. 4.2).

The variants are written by a separate LLM, once per input, and reused for every annotating model. With a cached
backend, rewriting the same text again costs nothing. Recommended rewriter: ``REWRITER_MODEL`` with
``REWRITER_SETTINGS`` (as in the paper's experiments). The prompts of version 2.0.0 are kept as
``prompts="original"``.
"""
from __future__ import annotations

import re
from typing import Optional

from ..backends.base import Backend
from .base import Transform

REWRITER_MODEL = "openai/gpt-6-luna"
REWRITER_SETTINGS = {"temperature": None, "max_tokens": 1500, "extra": {"reasoning": {"enabled": False}}}

# Default since 2.1.0: GPT-6 Luna (no temperature, reasoning off) with these prompts. Each prompt asks for an edit in
# every eligible sentence and lists the forms that keep the meaning; a judge model (Gemma 4 31B) found the meaning
# kept in 96% (M1), 84% (M2) and 98% (M3) of 50 rewrites each.
M1_VOICE = """Rewrite the text below so that some sentences change voice (active to passive, or passive to active), while the meaning stays exactly the same.

Rules:
1. Change the voice of every eligible sentence; leave a sentence unchanged only if its voice cannot be changed. Copy everything else word for word.
2. Only rearrange the words of those sentences. Do not replace words with other words.
3. Keep every fact, person, number, date, title and the tense unchanged. Do not add or remove information.
4. Leave headlines, questions and text inside quotation marks unchanged.

Example:
Original: The committee approved the plan.
Rewritten: The plan was approved by the committee.

Provide only the revised text, starting with the term “new text:”

Original Text:
{text}"""

M2_DOUBLE_NEGATION = """Rewrite the text below so that every eligible sentence gets one affirmative phrase turned into a double negation, while the meaning stays exactly the same. Copy everything else word for word.

A double negation has TWO negative parts that cancel out. Use only these safe forms:
A. "did not fail to" + verb: "met" -> "did not fail to meet"; "has kept" -> "has not failed to keep".
B. "not" + the exact opposite word: "won" -> "did not lose"; "is good" -> "is not bad"; "remembered" -> "did not forget"; "is true" -> "is not false".
C. "not" + the same word with a negative prefix (un-, in-, im-, dis-): "is possible" -> "is not impossible"; "is likely" -> "is not unlikely"; "agreed" -> "did not disagree".
If you are unsure that a word has an exact opposite, use form A (for verbs) or C (for adjectives).

Never do this:
- Add one "not" without an opposite word: "spared him" -> "did not spare him" reverses the meaning.
- Use a word that is only roughly opposite: "teased" -> "not concealed", "dragged into a stalemate" -> "not ended" change the meaning.

Self-check every change before you answer: remove both negative parts from your new phrase. You must get back exactly the original phrase. If not, undo the change and pick another phrase.

Rules:
1. Change one phrase in every eligible sentence; leave a sentence unchanged only if no phrase in it fits form A or B. Always change at least one phrase; form A works for almost any past-tense verb.
2. Keep all names, numbers, dates, titles and text inside quotation marks unchanged.
3. Leave headlines, questions and sentences that are already negative unchanged.
4. Do not add or remove information, sentences or comments.

Example:
Original: The team won the final. The coach praised the players, and the fans were happy.
Rewritten: The team did not lose the final. The coach did not fail to praise the players, and the fans were not unhappy.

Provide only the revised text, starting with the term “new text:”

Original Text:
{text}"""

M3_SYNONYM = """Rewrite the text below by replacing a few words with true synonyms, while the meaning stays exactly the same.

Rules:
1. Replace one word in every eligible sentence; leave a sentence unchanged only if no word in it has a true synonym. Copy everything else word for word.
2. Each replacement must be a true synonym that means exactly the same in that sentence.
3. Never replace names, places, organisations, sports, products, numbers, dates or titles.
4. Leave text inside quotation marks unchanged. Do not add or remove information.

Example:
Original: The company bought a large building.
Rewritten: The company purchased a big building.

Provide only the revised text, starting with the term “new text:”

Original Text:
{text}"""

PROMPTS = {"passive_active": M1_VOICE, "double_negation": M2_DOUBLE_NEGATION, "synonym": M3_SYNONYM}

# The prompts of toolbox 2.0.0 and the first paper version (LLaMA-3.1-8B-Instruct at temperature 0.2).
ORIGINAL_PROMPTS = {
    "passive_active": (
        "Review the text below and transform all sentences by converting active voice to passive voice and vice versa, "
        "where appropriate.\nProvide only the revised text, starting with the term “new text:”\n\nOriginal Text:\n{text}"),
    "double_negation": (
        "Review the text below and transform affirmative sentences into double negation sentences. (Double negation "
        "means using two negative elements within a clause or sentence, typically leading to a positive implication.) "
        "Ensure that the transformations maintain equivalent meanings.\nProvide only the revised text, starting with "
        "the term “new text:”\n\nOriginal Text:\n{text}"),
    "synonym": (
        "Review the text below and replace keywords with their synonyms. Ensure that the transformed sentences retain "
        "equivalent meanings.\nProvide only the revised text, without extra information, starting with the term "
        "”new text:”\n\nOriginal Text:\n{text}"),
}
PROMPT_SETS = {"default": PROMPTS, "original": ORIGINAL_PROMPTS}
PAPER_IDS = {"passive_active": "M1", "double_negation": "M2", "synonym": "M3"}


def rewrite_text(raw: Optional[str]) -> Optional[str]:
    """The rewritten text in a rewriter reply: everything after 'new text:' (if present), whitespace collapsed."""
    if not raw:
        return None
    m = re.search(r"new[ _]text\s*[:\-]", raw, re.I)
    t = raw[m.end():] if m else raw
    t = " ".join(t.strip().strip('"“”').split())
    return t or None


class LLMRewrite(Transform):
    """A text relation generated by an LLM. If the rewriter fails or returns nothing, the original text is used
    (the version is then identical to the original, as for a code relation that does not apply)."""

    def __init__(self, name: str, prompt: str, rewriter: Backend, paper_id: str = ""):
        if "{text}" not in prompt:
            raise ValueError("the prompt must contain {text}")
        self.name, self.prompt, self.rewriter, self.paper_id = name, prompt, rewriter, paper_id

    def apply(self, x: str) -> str:
        r = self.rewriter.complete([{"role": "user", "content": self.prompt.format(text=x)}])
        return rewrite_text(r.text) or x


def text_transforms(rewriter: Backend, include: Optional[list[str]] = None,
                    prompts: str = "default") -> list[LLMRewrite]:
    """M1-M3. ``prompts``: "default" (the paper's experiments) or "original" (version 2.0.0). Add your own relations
    with ``LLMRewrite(name, prompt, rewriter)``."""
    if prompts not in PROMPT_SETS:
        raise ValueError(f"prompts must be one of {list(PROMPT_SETS)}")
    chosen = PROMPT_SETS[prompts]
    names = include or list(chosen)
    return [LLMRewrite(n, chosen[n], rewriter, PAPER_IDS.get(n, "")) for n in names]
