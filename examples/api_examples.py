"""The three tasks with real models through OpenRouter (costs money; set OPENROUTER_API_KEY first).

Settings as in the paper: temperature 1, reasoning off, one answer per version; Claude Haiku rejects a temperature
parameter (it runs at its default of 1.0) and needs a longer output limit because it often explains before the tag.
"""
from pcs_annotator import PCS
from pcs_annotator.backends import Budget, Cache, OpenAICompatible
from pcs_annotator.tasks import NEWS_PROMPT, BugLocalization, TextClassification, VulnClassification

cache, budget = Cache(".pcs_cache.sqlite"), Budget(cap=0.50)      # replies are cached; stop before $0.50
off = {"reasoning": {"enabled": False}}
haiku = OpenAICompatible("anthropic/claude-haiku-5.5", temperature=None, max_tokens=160, extra=off, cache=cache,
                         budget=budget, name="haiku")
deepseek = OpenAICompatible("deepseek/deepseek-v4.1-flash", max_tokens=32, extra=off, cache=cache, budget=budget,
                            name="deepseek")

# 1. Text classification: M1-M3 written by GPT-6 Luna (no temperature, reasoning off, as in the paper)
rewriter = OpenAICompatible("openai/gpt-6-luna", temperature=None, max_tokens=1500, extra=off, cache=cache,
                            budget=budget, name="rewriter")
news = PCS(TextClassification(["Fake", "Real"], NEWS_PROMPT, rewriter=rewriter), haiku)
print(news.predict("Aliens landed in New York yesterday, officials confirmed."))

# 2. Vulnerability classification of a C function
vuln = PCS(VulnClassification(), deepseek)
print(vuln.predict(open("func.c").read()))

# 3. Bug localization, two models combined (equal weights; call .calibrate(xs, golds) to fit weights)
loc = PCS(BugLocalization(), [haiku, deepseek])
r = loc.predict(open("func.c").read())
print(r.prediction, r.confidence)
print(f"spent ${budget.spent:.4f}")
