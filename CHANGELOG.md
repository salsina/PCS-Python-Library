# Changelog

## 2.1.0

**Changed**
- New default prompts for the text rewrites M1-M3. Each asks for one meaning-preserving edit in every eligible
  sentence and lists the safe forms; a judge model found the meaning kept in 96% (M1), 84% (M2) and 98% (M3) of 50
  rewrites each. The prompts of 2.0.0 stay available as `mr_prompts="original"` (`--mr-prompts original`).
- Recommended rewriter: `openai/gpt-6-luna` with no temperature, reasoning off and `max_tokens=1500`
  (`transforms.REWRITER_MODEL`, `transforms.REWRITER_SETTINGS`). The command line uses it by default
  (was LLaMA-3.1-8B at temperature 0.2); `--rewriter-temperature` and `--rewriter-max-tokens` change the settings.
- Author order in the package metadata now follows the paper (and LICENSE): Sina Salimian, Anik Islam, Gias Uddin,
  Shaina Raza, Henry Leung.

## 2.0.0

A rewrite that extends PCS from text classification to source code.

**New**
- Three built-in tasks: text classification, C/C++ vulnerability classification and C/C++ bug localization.
- Eight program rewrites for C and C++ (M4-M11), built on tree-sitter and checked for behaviour preservation with
  gcc and g++, and line alignment, so answers that refer to lines of the input can be compared across rewrites.
- A `Task` interface: a new task needs only its answer space, rewrites, alignment and ground truth.
- Equal weights by default, so no labelled data is needed. Fitted weights use constrained least squares, which
  replaces the genetic algorithm.
- Several models with shared version weights and model weights.
- Any OpenAI-compatible endpoint (OpenRouter, OpenAI, Groq, vLLM, Ollama), with a reply cache, resume and a
  spending cap.
- `pcs_annotator.eval`: AUROC, ECE, Brier, paired cluster bootstrap, recalibration, and the baselines
  self-consistency, SPUQ, BSDetector, SelfCheckGPT and verbalized 1S top-2.
- `pcs-annotator` command line.

**Removed**
- The 0.x interface `PCS(prompt=..., dataset_path=..., annotators=...)` and the LangChain dependency.

**Fixed (compared with 0.2.3)**
- "Not vulnerable" is no longer read as "Vulnerable".
- Custom rewrites are used, not only registered.

## 0.2.3 and earlier

Text classification with three LLM-written rewrites (see the GitHub history).
