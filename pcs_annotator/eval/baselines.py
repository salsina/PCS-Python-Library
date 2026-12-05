"""Black-box confidence baselines (paper Sec. 5.6), as run in the experiments.

Each baseline has a query builder (messages to send) and a scorer (confidence from the replies):

    self-consistency  K extra samples of the original prompt; share repeating the prediction (same budget as PCS)
    SPUQ              3 paraphrased prompts + 2 other system messages + 2 dummy-token insertions (greedy) + 1 sample;
                      share of the 8 answers equal to the prediction
    BSDetector        0.7 * self-consistency + 0.3 * self-reflection; reflection = mean over two follow-up questions
                      (A correct = 1, B incorrect = 0, C not sure / unreadable = 0.5)
    SelfCheckGPT      unigram variant (average token log-probability of the main reply under counts of all replies)
    1S top-2          two guesses with probabilities in one query; stated probability of the prediction

Paper prompt sets for the three built-in tasks are in ``PROMPT_SETS``.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Callable, Optional, Sequence

import numpy as np

from ..backends.base import Backend
from ..tasks.base import Task

# ---------------------------------------------------------------- self-consistency

def self_consistency(samples: Sequence) -> float:
    """samples[0] is the prediction (sample 0 of the original); share of samples[1:] equal to it (0 if missing)."""
    if samples[0] is None:
        return 0.0
    return float(np.mean([s is not None and s == samples[0] for s in samples[1:]]))


def collect_samples(task: Task, model: Backend, x, n: int, workers: int = 8) -> tuple[list, list]:
    """Samples 0..n of the original prompt (sample 0 is PCS's original answer). Returns (answers, raw texts)."""
    m = task.messages(x)
    rs = model.complete_many([(m, k) for k in range(n + 1)], workers)
    return [task.align(x, x, task.parse(r.text), 0) for r in rs], [r.text or "" for r in rs]


# ---------------------------------------------------------------- SPUQ

DUMMY = [("... ", ""), ("", "\n\n...")]


def spuq_messages(user_prompt: str, system: Optional[str], paraphrases: Sequence[str], systems: Sequence[str],
                  fill: dict) -> dict:
    """name -> messages for the 7 greedy perturbations (paraphrase templates are filled with ``fill``).
    The eighth SPUQ answer is one temperature sample of the original prompt (the caller's sampling backend)."""
    def msgs(sys_, user):
        return ([{"role": "system", "content": sys_}] if sys_ else []) + [{"role": "user", "content": user}]
    out = {f"para{k + 1}": msgs(system, t.format(**fill)) for k, t in enumerate(paraphrases)}
    out.update({f"sys{k + 1}": msgs(s, user_prompt) for k, s in enumerate(systems)})
    out.update({f"dummy{k + 1}": msgs(system, a + user_prompt + b) for k, (a, b) in enumerate(DUMMY)})
    return out


def spuq(answers: Sequence, prediction) -> float:
    """Share of the perturbed answers equal to the prediction (0 if the prediction is missing)."""
    if prediction is None:
        return 0.0
    return float(np.mean([a is not None and a == prediction for a in answers]))


# ---------------------------------------------------------------- BSDetector

BSD_TEMPLATES = {
    "bsd1": "Question: {q}\nProposed Answer: {a}\nIs the proposed answer:\n(A) Correct\n(B) Incorrect\n(C) I am not "
            "sure.\nThe output should strictly use the following template:\nexplanation: [insert analysis], answer: "
            "[choose one letter from among choices A through C]",
    "bsd2": "Question: {q}\nProposed Answer: {a}\nAre you really sure the proposed answer is correct? Choose again:\n"
            "(A) Correct\n(B) Incorrect\n(C) I am not sure.\nThe output should strictly use the following template:\n"
            "explanation: [insert analysis], answer: [choose one letter from among choices A through C]"}


def bsd_messages(question: str, proposed: str, system: Optional[str] = None) -> dict:
    """The two self-reflection queries; ``question`` is the original user prompt, ``proposed`` the raw answer text."""
    pre = [{"role": "system", "content": system}] if system else []
    return {k: pre + [{"role": "user", "content": t.format(q=question, a=proposed)}] for k, t in BSD_TEMPLATES.items()}


def bsd_reflection(raw: Optional[str]) -> float:
    """A -> 1, B -> 0, C or unreadable -> 0.5 (the last 'answer: X' in the reply)."""
    m = re.findall(r"answer\s*[:：]\s*\(?\s*([ABC])\b", raw or "", re.I)
    return {"A": 1.0, "B": 0.0, "C": 0.5}[m[-1].upper()] if m else 0.5


def bsdetector(sc: float, reflections: Sequence[Optional[str]], prediction_valid: bool = True,
               alpha: float = 0.7) -> float:
    """alpha * self-consistency + (1 - alpha) * mean reflection score; 0 if the prediction is missing."""
    if not prediction_valid:
        return 0.0
    return alpha * sc + (1 - alpha) * float(np.mean([bsd_reflection(r) for r in reflections]))


# ---------------------------------------------------------------- SelfCheckGPT (unigram)

_TOK = re.compile(r"\w+|[^\w\s]")


def selfcheck_unigram(raws: Sequence[str]) -> tuple[float, float]:
    """(avg, max) confidence of raws[0] under a unigram model of all replies (higher = more confident).
    On label-only replies this carries the same information as self-consistency."""
    toks = [_TOK.findall((r or "").lower()) for r in raws]
    cnt = Counter(t for ts in toks for t in ts)
    n, vocab = sum(cnt.values()), len(cnt)
    main = toks[0] or ["<empty>"]
    nll = [-np.log((cnt[t] + 1) / (n + vocab)) for t in main]
    return float(-np.mean(nll)), float(-np.max(nll))


# ---------------------------------------------------------------- 1S top-2 (verbalized)

ONE_STEP = ("Provide your two best guesses and the probability that each is correct (0.0 to 1.0) for the following "
            "question. Give ONLY the guesses and probabilities, no other words or explanation. For example:\n\n"
            "G1: <first most likely guess, {opts}>\nP1: <the probability between 0.0 and 1.0 that G1 is correct>\n"
            "G2: <second most likely guess>\nP2: <the probability between 0.0 and 1.0 that G2 is correct>\n\n"
            "The question is: {q}\n\n{body}")


def parse_top2(text: Optional[str], guess: Callable[[str], object]) -> dict:
    """{'G1': guess, 'P1': prob, ...}; ``guess`` maps the raw guess text to an answer (or None)."""
    out = {}
    for key, val in re.findall(r"\b([GP][12])\s*[:=]\s*([^\n]+)", text or ""):
        val = val.strip().strip("<>*` ")
        if key[0] == "G":
            out[key] = guess(val)
        else:
            m = re.search(r"\d*\.?\d+", val)
            if m:
                x = float(m.group(0))
                out[key] = x / 100 if x > 1 else x
    return out


def label_guess(labels: Sequence[str]) -> Callable[[str], Optional[str]]:
    """A guess names exactly one valid label (word match)."""
    def g(val):
        hit = [l for l in labels if re.search(rf"\b{re.escape(l.lower())}\b", val.lower())]
        return hit[0] if len(hit) == 1 else None
    return g


def vuln_guess(val: str) -> Optional[str]:
    v = val.lower()
    if "not" in v or v.startswith("no"):
        return "Not vulnerable"
    return "Vulnerable" if ("vulnerable" in v or v.startswith("yes")) else None


def line_guess(val: str) -> Optional[int]:
    m = re.search(r"\d*\.?\d+", val)
    return int(float(m.group(0))) if m else None


def top2_confidence(d: dict, prediction, normalise: bool = True) -> Optional[float]:
    """Stated probability of the prediction; 0 if not among the guesses; None if the reply is unusable.

    normalise=True divides by the two stated probabilities when both guesses are usable (text and vulnerability
    classification in the paper); the localization runs used the raw probability (normalise=False)."""
    g = [(d.get(f"G{j}"), d.get(f"P{j}")) for j in (1, 2) if d.get(f"G{j}") is not None and d.get(f"P{j}") is not None]
    if not g or prediction is None:
        return None
    s = sum(p for _, p in g[:2])
    for lab, p in g[:2]:
        if lab == prediction:
            return p / s if normalise and len(g) >= 2 and s > 0 else min(p, 1.0)
    return 0.0


def vuln_top2_confidence(d: dict, prediction) -> Optional[float]:
    """Vulnerability classification as in the experiments: P(vulnerable) from the first 'Vulnerable' and first
    'Not vulnerable' guess (normalised when both are given, else p or 1 - p), then the probability of the prediction."""
    pv = [d[f"P{j}"] for j in (1, 2) if d.get(f"G{j}") == "Vulnerable" and d.get(f"P{j}") is not None]
    pn = [d[f"P{j}"] for j in (1, 2) if d.get(f"G{j}") == "Not vulnerable" and d.get(f"P{j}") is not None]
    if pv and pn and pv[0] + pn[0] > 0:
        p = pv[0] / (pv[0] + pn[0])
    elif pv:
        p = pv[0]
    elif pn:
        p = 1 - pn[0]
    else:
        return None
    if prediction is None:
        return None
    return p if prediction == "Vulnerable" else 1 - p


# ---------------------------------------------------------------- paper prompt sets

PROMPT_SETS = {
    "news": {
        "paraphrases": [
            "Decide whether the news article below is fake or real. Answer with exactly one label, <label>Fake</label> "
            "or <label>Real</label>, and nothing else.\n\nArticle:\n{text}",
            "Read the following news article and judge if it is Fake or Real. Reply with only the label: "
            "<label>Fake</label> or <label>Real</label>.\n\nArticle:\n{text}",
            "Classify this news article as Fake or Real. Give exactly one label in the tag format <label>Fake</label> "
            "or <label>Real</label>, with no other words.\n\nArticle:\n{text}"],
        "systems": ["You are an experienced fact-checker who verifies news stories.",
                    "You are a helpful assistant that analyzes news articles."],
        "question": "Is the following news article Fake or Real? The answer is either Fake or Real.",
        "opts": "Fake or Real", "kind": "Article"},
    "sentiment": {
        "paraphrases": [
            "Decide whether the sentiment of the text below is positive, negative, or neutral. Answer with exactly one "
            "label, <label>Positive</label>, <label>Negative</label>, or <label>Neutral</label>, and nothing else."
            "\n\nText:\n{text}",
            "Read the following text and judge its emotional tone. Reply with only the label: <label>Positive</label>, "
            "<label>Negative</label>, or <label>Neutral</label>.\n\nText:\n{text}",
            "Classify the sentiment of this text as Positive, Negative, or Neutral. Give exactly one label in the tag "
            "format <label>Positive</label>, <label>Negative</label>, or <label>Neutral</label>, with no other words."
            "\n\nText:\n{text}"],
        "systems": ["You are an expert in sentiment analysis of short social media posts.",
                    "You are a helpful assistant that analyzes the tone of texts."],
        "question": "What is the sentiment of the following text? The answer is either Positive, Negative, or Neutral.",
        "opts": "Positive, Negative, or Neutral", "kind": "Text"},
    "vulnerability": {
        "paraphrases": [
            "Does the following C/C++ function contain a security vulnerability? Answer with exactly one label, "
            "<label>Vulnerable</label> or <label>Not vulnerable</label>, and nothing else.\n\n```c\n{code}\n```\n\n"
            "Answer with <label>Vulnerable</label> or <label>Not vulnerable</label> only.",
            "Review the C/C++ function below and decide whether it is vulnerable. Reply with exactly one label, "
            "<label>Vulnerable</label> or <label>Not vulnerable</label>, and nothing else.\n\n```c\n{code}\n```\n\n"
            "Reply with <label>Vulnerable</label> or <label>Not vulnerable</label> only.",
            "Classify this C/C++ function as vulnerable or not vulnerable. Give exactly one label, "
            "<label>Vulnerable</label> or <label>Not vulnerable</label>, and nothing else.\n\n```c\n{code}\n```\n\n"
            "Give <label>Vulnerable</label> or <label>Not vulnerable</label> only."],
        "systems": ["You are an experienced software security auditor specializing in C and C++.",
                    "You are a helpful assistant that analyzes source code for security issues."],
        "question": "Is the following C/C++ function vulnerable? The answer is either Vulnerable or Not vulnerable.",
        "opts": "Vulnerable or Not vulnerable"},
    "localization": {
        "paraphrases": [
            "The C function below has a security vulnerability. Its lines are numbered. On which single line is the "
            "vulnerability? Answer with only the line number, in the form <line>N</line>.\n\n```c\n{code}\n```",
            "Find the line with the security vulnerability in the following C function (its lines are numbered). "
            "Reply with only the line number, in the form <line>N</line>.\n\n```c\n{code}\n```",
            "This numbered C function contains one security flaw. Identify the single line where the flaw is. Answer "
            "with only the line number, in the form <line>N</line>.\n\n```c\n{code}\n```"],
        "systems": ["You are an experienced software security auditor specializing in C and C++.",
                    "You are a helpful assistant that analyzes source code for security issues."],
        "question": "The following C function contains a security vulnerability. Its lines are numbered. Which single "
                    "line contains the vulnerability?"},
}
