"""Command line: pcs-annotator predict | calibrate.

    pcs-annotator predict --task loc --model anthropic/claude-haiku-5.5 --max-tokens 160 --no-temperature \\
        --input func.c
    pcs-annotator calibrate --task vuln --model deepseek/deepseek-v4.1-flash --data cal.jsonl --out weights.json
    pcs-annotator predict --task vuln --model deepseek/deepseek-v4.1-flash --weights weights.json --data test.jsonl

Data files are JSONL with one object per line: {"input": <text or C function>, "gold": <label | bug line(s)>}
("gold" only for calibrate). Text tasks need --labels and a prompt (--preset news|sentiment, or --prompt with {text}).
The API key is read from the environment variable named by --key-env (default OPENROUTER_API_KEY).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .backends import OPENROUTER, Budget, Cache, OpenAICompatible
from .core.weights import Weights
from .pcs import PCS
from .tasks import NEWS_PROMPT, SENTIMENT_PROMPT, BugLocalization, TextClassification, VulnClassification
from .transforms.text import PROMPT_SETS, REWRITER_MODEL

PRESETS = {"news": (NEWS_PROMPT, ["Fake", "Real"]), "sentiment": (SENTIMENT_PROMPT, ["Positive", "Negative", "Neutral"])}


def build(a):
    cache = Cache(a.cache) if a.cache else None
    budget = Budget(a.cap)
    extra = {} if a.reasoning is None else {"reasoning": {"enabled": a.reasoning == "on"}}
    models = [OpenAICompatible(m, base_url=a.base_url, api_key_env=a.key_env, max_tokens=a.max_tokens,
                               temperature=None if a.no_temperature else a.temperature, extra=extra, cache=cache,
                               budget=budget) for m in a.model]
    if a.task == "text":
        prompt, labels = PRESETS[a.preset] if a.preset else (a.prompt, None)
        labels = a.labels or labels
        if not prompt or not labels:
            sys.exit("text tasks need --preset, or --prompt and --labels")
        rw_extra = extra or ({"reasoning": {"enabled": False}} if a.base_url == OPENROUTER else {})
        rewriter = OpenAICompatible(a.rewriter, base_url=a.base_url, api_key_env=a.key_env,
                                    temperature=a.rewriter_temperature, max_tokens=a.rewriter_max_tokens,
                                    extra=rw_extra, cache=cache, budget=budget, name="rewriter")
        task = TextClassification(labels, prompt, rewriter=rewriter, mr_prompts=a.mr_prompts)
    elif a.task == "vuln":
        task = VulnClassification(braces_first=not a.swap_only, lang=a.lang)
    else:
        task = BugLocalization(braces_first=not a.swap_only, lenient=a.lenient, lang=a.lang)
    weights = Weights.from_json(a.weights) if getattr(a, "weights", None) else None
    return PCS(task, models, weights=weights, workers=a.workers), budget


def read_data(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pcs-annotator", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("predict", "calibrate"):
        p = sub.add_parser(name)
        p.add_argument("--task", choices=["text", "vuln", "loc"], required=True)
        p.add_argument("--model", action="append", required=True, help="repeat for several models")
        p.add_argument("--base-url", default=OPENROUTER)
        p.add_argument("--key-env", default="OPENROUTER_API_KEY")
        p.add_argument("--temperature", type=float, default=1.0)
        p.add_argument("--no-temperature", action="store_true", help="omit temperature (models that reject it)")
        p.add_argument("--max-tokens", type=int, default=32)
        p.add_argument("--reasoning", choices=["on", "off"], help="OpenRouter reasoning switch (paper: off)")
        p.add_argument("--cache", default=".pcs_cache.sqlite", help="reply cache ('' to disable)")
        p.add_argument("--cap", type=float, default=None, help="stop before spending more than this many USD")
        p.add_argument("--workers", type=int, default=8)
        p.add_argument("--swap-only", action="store_true", help="M5 without adding braces first")
        p.add_argument("--lenient", action="store_true", help="loc: also read malformed answers such as '<10>N'")
        p.add_argument("--lang", choices=["auto", "c", "cpp"], default="auto", help="code language (default: detect)")
        p.add_argument("--preset", choices=list(PRESETS))
        p.add_argument("--prompt")
        p.add_argument("--labels", nargs="+")
        p.add_argument("--rewriter", default=REWRITER_MODEL, help="model that writes the text rewrites M1-M3")
        p.add_argument("--rewriter-temperature", type=float, default=None, help="default: omitted (GPT-6 Luna)")
        p.add_argument("--rewriter-max-tokens", type=int, default=1500)
        p.add_argument("--mr-prompts", choices=list(PROMPT_SETS), default="default",
                       help="M1-M3 prompts: default, or original (version 2.0.0, with LLaMA-3.1-8B at temperature 0.2)")
        p.add_argument("--data", help="JSONL file")
        if name == "predict":
            p.add_argument("--input", help="a single input file (C function or text)")
            p.add_argument("--weights")
        else:
            p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    pcs, budget = build(a)
    if a.cmd == "calibrate":
        rows = read_data(a.data)
        W = pcs.calibrate([r["input"] for r in rows], [r["gold"] for r in rows])
        W.to_json(a.out)
        print(json.dumps({"weights": dict(zip(W.versions, W.w.round(4).tolist())),
                          "model_weights": None if W.v is None else dict(zip(W.models, W.v.round(4).tolist())),
                          "spent_usd": round(budget.spent, 4)}, indent=2))
        return
    xs = [Path(a.input).read_text()] if a.input else [r["input"] for r in read_data(a.data)]
    for r in pcs.predict_many(xs):
        print(json.dumps({"prediction": r.prediction, "confidence": round(r.confidence, 4),
                          "scores": {str(k): round(v, 4) for k, v in r.scores.items()}, "answers": r.answers}))
    print(json.dumps({"spent_usd": round(budget.spent, 4)}), file=sys.stderr)


if __name__ == "__main__":
    main()
