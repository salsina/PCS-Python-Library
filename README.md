# PCS Annotator: A Python Library for Confidence Scoring of LLM Answers on Text and Code

PCS (Perceived Confidence Scoring) tells you how much to trust an answer from a black-box LLM. It rewrites the input
in ways that should not change the correct answer (metamorphic relations), asks the LLM about every version, and
combines the answers in a weighted vote. Version 2 supports three tasks:

| Task | Answer | Rewrites |
|---|---|---|
| Text classification | a label (e.g. Fake / Real) | M1–M3: voice change, double negation, synonyms |
| C/C++ vulnerability classification | Vulnerable / Not vulnerable | M4–M11: eight program transformations |
| C/C++ bug localization | a line number | M4–M11, with answers mapped back to the original lines |

## How to Install

```bash
pip install "pcs-annotator[code]"
```

The `[code]` extra adds the C and C++ parsers (tree-sitter) needed for the code tasks. Use `pcs-annotator[code,eval]` to also
get the evaluation tools.

## How to Use

```python
from pcs_annotator import PCS
from pcs_annotator.backends import OpenAICompatible
from pcs_annotator.tasks import TextClassification, VulnClassification, BugLocalization
```

### Choose a Model

Any OpenAI-compatible endpoint works: OpenRouter (default), OpenAI, Groq, Together, or a local vLLM or Ollama server.

```python
model = OpenAICompatible("deepseek/deepseek-v4.1-flash", temperature=1.0, max_tokens=32)
```

### Choose a Task

```python
task = BugLocalization()                       # which line of a C/C++ function holds the bug?
task = VulnClassification()                    # is a C/C++ function vulnerable?
task = TextClassification(["Fake", "Real"], NEWS_PROMPT, rewriter=rewriter)   # text: see below
```

### Annotate

```python
pcs = PCS(task, model)
result = pcs.predict(open("func.c").read())
```

## 🔧 Customizing Hyperparameters

The `PCS` class lets you choose the task, one or more models, the rewrites, and the weights.

### 📌 Example Usage

```python
from pcs_annotator import PCS
from pcs_annotator.backends import OpenAICompatible
from pcs_annotator.tasks import NEWS_PROMPT, TextClassification

off = {"reasoning": {"enabled": False}}
rewriter = OpenAICompatible("openai/gpt-6-luna", temperature=None, max_tokens=1500, extra=off)
annotators = [
    OpenAICompatible("anthropic/claude-haiku-5.5", temperature=None, max_tokens=160, name="haiku"),
    OpenAICompatible("deepseek/deepseek-v4.1-flash", temperature=1.0, max_tokens=32, name="deepseek"),
]

pcs = PCS(
    task=TextClassification(["Fake", "Real"], NEWS_PROMPT, rewriter=rewriter),
    models=annotators,
)

print(pcs.predict("Aliens landed in New York yesterday."))
```

### 🖨️ Output

`.predict()` returns a `Result`:

```python
result.prediction    # 'Fake': the answer on the original input (several models: their majority)
result.confidence    # 0.25: how much weight agrees with that answer
result.scores        # {'Fake': 0.25, 'Real': 0.75}: score of every answer that got a vote
result.answers       # {'haiku': {'original': 'Fake', 'passive_active': 'Real', ...}, ...}
```

For bug localization the answers are line numbers of the original function, e.g. `prediction=11, confidence=0.16`.

### 🧪 Try It Without an API Key

```bash
python examples/offline_demo.py
```

A toy model answers line 11 on the original C function but finds the real flaw on most rewrites. PCS gives line 11 a
confidence of 0.33, where self-consistency would give 1.00.

# Configuration

## 🔹 Task (`task`)
Defines what the LLMs are asked and how their answers are compared.
* **Options**:
   * `TextClassification(labels, prompt, rewriter=...)`: the prompt must contain `{text}` and ask for
     `<label>...</label>`. Ready-made prompts: `NEWS_PROMPT`, `SENTIMENT_PROMPT`.
   * `VulnClassification()`: answers `Vulnerable` or `Not vulnerable`.
   * `BugLocalization()`: answers a line number, counted over the function's non-blank lines from 1.
* **Customization**:
   * `transforms=[...]` replaces the default rewrites (see below).
   * `lang="auto"` (default) detects C or C++; `lang="c"` or `lang="cpp"` forces one.
   * `braces_first=False` makes M5 (branch swap) swap only, without adding braces first.
   * `assume_builtin_types=True` lets M9 and M10 rewrite C++ expressions too (see Notes).
   * `BugLocalization(lenient=True)` also reads malformed answers such as `<10>N`, which some small local models
     produce.

## 🔹 Annotators (`models`)
Defines the LLM or list of LLMs used for annotation.
* **Default Value**: none; pass one model or a list.
* **Customization**:
   * One model: `PCS(task, model)`.
   * Several models: `PCS(task, [model_a, model_b, model_c])`. The prediction is the majority of their answers on the
     original input, and the confidence combines their scores with model weights.
   * Each model needs a unique `name`.

## 🔹 Model Settings (`OpenAICompatible`)
Determines how each model is called.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `model` | – | Provider model id, e.g. `"anthropic/claude-haiku-5.5"` |
| `base_url` | OpenRouter | Endpoint root, e.g. `"http://localhost:8000/v1"` for a local vLLM server |
| `api_key_env` | `"OPENROUTER_API_KEY"` | Name of the environment variable that holds the key |
| `temperature` | `1.0` | Sampling temperature; `None` leaves it out, for models that reject it (e.g. Claude Haiku) |
| `max_tokens` | `32` | Output limit; raise it for models that explain before answering |
| `extra` | `{}` | Extra request fields, e.g. `{"reasoning": {"enabled": False}}` on OpenRouter |
| `cache` | none | `Cache("file.sqlite")`: stores every reply, so a stopped run resumes without paying twice |
| `budget` | no cap | `Budget(cap=1.00)`: stops before a new call once this many US dollars are spent |

## 🔹 API Keys
The key is read from an environment variable (or a `.env` file loaded by your own code). It is never stored or cached.

| Provider | Set this variable | Then use |
|----------|-------------------|----------|
| OpenRouter | `OPENROUTER_API_KEY` | the default `base_url` |
| OpenAI | `OPENAI_API_KEY` | `base_url="https://api.openai.com/v1", api_key_env="OPENAI_API_KEY"` |
| Groq | `GROQ_API_KEY` | `base_url="https://api.groq.com/openai/v1", api_key_env="GROQ_API_KEY"` |
| Local vLLM / Ollama | any value, e.g. `LOCAL_KEY=x` | `base_url="http://localhost:8000/v1", api_key_env="LOCAL_KEY"` |

## 🔹 Text Mutator (`rewriter`)
Determines the LLM that writes the text rewrites M1–M3. The code tasks need no rewriter, because their rewrites are
rule-based.
* **Recommended Model**: `"openai/gpt-6-luna"` with no temperature, reasoning off and `max_tokens=1500`, as in the
  paper (`pcs_annotator.transforms.REWRITER_MODEL` and `REWRITER_SETTINGS`).
* **Prompts**: each prompt asks for one meaning-preserving edit in every eligible sentence and lists the safe forms
  (M1 voice change, M2 double negation such as "did not fail to", M3 true synonyms). A judge model found the meaning
  kept in 96% (M1), 84% (M2) and 98% (M3) of 50 rewrites each.
* **Customization**:
   * Pass any model as `rewriter=`. With a cache, each text is rewritten only once.
   * `TextClassification(..., mr_prompts="original")` uses the prompts of version 2.0.0 (written for
     `"meta-llama/llama-3.1-8b-instruct"` at temperature 0.2). On the command line: `--mr-prompts original`.

## ⚙️ Weights (`weights` and `calibrate`)

PCS combines the versions with one weight each (and, for several models, one weight per model).

### 🔧 Options

| Option | Description |
|--------|-------------|
| Equal weights | Every version counts the same. **No labelled data needed.** *(default; as good as fitted weights in the paper)* |
| `pcs.calibrate(inputs, golds)` | **Constrained least squares**: fits the weights on labelled examples. Weights stay non-negative and sum to 1. |
| `PCS(task, model, weights=Weights.from_json("w.json"))` | Reuse weights saved with `pcs.weights.to_json("w.json")`. |

`golds` are labels for classification and the bug line (or a list of bug lines) for localization.

## 🖥️ Command Line

```bash
pcs-annotator predict --task loc --model anthropic/claude-haiku-5.5 --no-temperature --max-tokens 160 --input func.c
pcs-annotator calibrate --task vuln --model deepseek/deepseek-v4.1-flash --data cal.jsonl --out weights.json
pcs-annotator predict --task text --preset news --model deepseek/deepseek-v4.1-flash --data test.jsonl
```

Data files are JSONL, one `{"input": ..., "gold": ...}` per line. Run `pcs-annotator predict --help` for all options.

## ➕ Adding a Custom Metamorphic Relation (MR)

**For text**, give a prompt containing `{text}` that asks for a reply starting with `new text:`:

```python
from pcs_annotator.tasks import NEWS_PROMPT, TextClassification
from pcs_annotator.transforms import LLMRewrite, text_transforms

custom_negation = LLMRewrite(
    "custom_negation",
    "Transform all affirmative statements in the following text into their negated forms.\n"
    "Start the response with 'new text:' and include only the revised text.\n\nOriginal Text:\n{text}",
    rewriter,
)
task = TextClassification(["Fake", "Real"], NEWS_PROMPT,
                          transforms=text_transforms(rewriter) + [custom_negation])
```

**For code**, subclass `Transform` and return the rewritten function. If the rewrite does not apply, return the input
unchanged:

```python
from pcs_annotator.tasks import BugLocalization
from pcs_annotator.transforms import Transform, code_transforms

class RenameHelper(Transform):
    name = "rename_helper"
    def apply(self, code):
        return code.replace("helper_0(", "func_a(")

task = BugLocalization(transforms=code_transforms() + [RenameHelper()])
```

## ➕ Adding a Custom Task

Subclass `Task`, or `ClassificationTask` for a fixed label set, and define four methods:
* `messages(x)`: the prompt;
* `parse(raw)`: the answer in a reply, or `None`;
* `candidates(x)`: the possible answers;
* `truth(gold)`: the set of correct answers.

If answers refer to positions in the input, as line numbers do, also define `align(x, x_k, answer, k)` to map an
answer on version `k` back to the original. Voting, weights, several models and calibration are shared.

## 📊 Evaluation Tools

`pcs_annotator.eval` (install with `[eval]`) contains the paper's evaluation:
* AUROC, ECE and Brier score;
* paired bootstrap confidence intervals;
* repeated k-fold PCS and Platt / isotonic recalibration;
* the baselines self-consistency, SPUQ, BSDetector, SelfCheckGPT and verbalized 1S top-2, with the paper's prompts.

## 📝 Notes

* **Cost:** each input costs K + 1 queries per model: 4 for text, 9 for code. A version that a rewrite leaves
  unchanged is still queried.
* **Missing answers:** an answer that cannot be read votes for nothing. If the answer on the original input cannot be
  read, the confidence is 0.
* **Not probabilities:** PCS scores measure agreement. Use `eval.recalibrate` if you need calibrated probabilities.
* **Weak models:** when a model performs near chance, no consistency signal, including PCS, is informative.
* **C and C++:** the program rewrites keep behaviour in both languages: the tests compile C programs with gcc and
  C++ programs with g++ before and after every rewrite. In C++, comparison reversal (M9) and explicit conditions
  (M10) are skipped by default, because the operators may be overloaded; set `assume_builtin_types=True` if your
  code compares only built-in types. Code that does not parse, often because of unexpanded macros, is left unchanged.
* **Upgrading from 0.x:** version 2 replaces the 0.x interface `PCS(prompt=..., dataset_path=..., annotators=...)`.
  See `CHANGELOG.md`.

