# Virtual60

**22 December 2026 · [Compact-core distillation and factual retention](docs/research/COREKD-COREFACT-2026-12-22.md).** Equal-cost CE beat KD; the teacher learned partial paired-key preferences but failed dependable factual recall and refusal. Research paused at this checkpoint.

**[Mini v6.1 to v8](docs/research/AD18.md)** · On 403 answerable English questions, Mini v7 scored 48 exact answers, v8 scored 41 and Qwen scored 143. [Next experiment](ROADMAP.md#mini-v9).

[Русский README](README.ru.md) · [Research chronology](docs/research/CHRONOLOGY.md) · [Changelog](CHANGELOG.md) · [Current research status](docs/research/STATUS.md#english)

**21 December 2026 · [Routing across four KN5 indexes](docs/research/AD17.md)**. Macro top-1 rose from 25.78% to 33.16% across eight panels. Technical accuracy fell in both languages. Transfer to new authors remains untested.

Virtual60 is a research toolkit for asking a narrow question: **when does a compact representation or saved experience help, and how can we tell a supported answer from a conditional plan?** The project grew from structured linear algebra and model-compression experiments into tests of evidence, learned operations, and reproducible restart behavior. The public source release presents offline reference examples. It is not a new general-purpose language model, a CAD system, or an autonomous application agent.

## Try the offline reference examples

From the checkout root, with Python **3.10 or later**:

~~~sh
python -B -X utf8 -m smoke
~~~

For a stricter source-run check that ignores the Python environment and site packages:

~~~sh
python -B -E -S -X utf8 -m smoke
~~~

The smoke command runs unit tests and bounded examples. It uses the standard library, CPU only, synthetic data and temporary files under the checkout. It needs no package install, API key, model weights, network, GPU, private repository, or third-party benchmark files. This is a local reference check, not a reconstruction of every historical run. A failed test or example is a failure of the check, not an instruction to fetch anything.

To run just one component:

~~~sh
python -B -X utf8 -m typed_memory demo
python -B -X utf8 -m compression.demo
python -B -X utf8 -m cognitive
~~~

The typed-memory example replays a small event history and reports scoped facts and refusals. The compression demo evaluates a finite arithmetic example, not a neural model. The cognitive examples include ternary procedure learning, fresh-process reading and revocation, a small dependency graph, and a one-box planning simulation. A conditional result is not an observed fact. The mismatch and correct refusal are intentional parts of the examples.

## How to read the repository

| Area | Purpose |
|---|---|
| [compression/](compression/README.md) | Compact structured arithmetic and equal-budget comparison concepts; no pretrained weights. |
| cognitive/ | Vetted finite examples for procedure learning, reuse, scope, toy geometry and evidence handling. |
| typed_memory/ and examples/ | Strict typed input, versioned snapshots, scoped deterministic resolution and synthetic events. This path does not parse arbitrary natural language with a model. |
| [docs/research/](docs/research/CHRONOLOGY.md) | Sanitized historical results with denominators, controls and clear no-go decisions. |
| [CONTRIBUTING](CONTRIBUTING.md) and [SECURITY](SECURITY.md) | How to propose a bounded change or report a security concern without exposing private data. |

The `research/` tree preserves selected historical source for inspection. It is not part of the runnable reference packages, the smoke test or default CI and does not recreate the original training and evaluation environments. Python 3.10+ applies only to the offline reference examples. See the [historical source guide](docs/research/ORIGINALS.md), [early results](docs/research/EARLY_CHRONOLOGY.md), and [roadmap](ROADMAP.md). Archived CUDA files are included for inspection, not for building; generated weight includes are absent. Use the documented smoke command rather than recursive test discovery over the archive.

### A note on the name and the evidence

In an early experiment a factorized expression formally described 2⁶⁰ matrix entries. Those entries were tied to 2,560 trainable numbers, **not** 2⁶⁰ independent weights. Later experiments measured the cost of the actual file, observed next-token loss, solved toy cases, tool calls and abstentions separately. A short representation may recover a selected coordinate or cut replay work without improving model quality, whole-system memory, or elapsed time.

Some experiments used a third-party model and dense GPU evaluation. Their data, binaries and execution environment are not in the CPU runtime. The chronology includes failures and scope boundaries explicitly: no result here establishes GPT equivalence, arbitrary command learning, reliable natural-language control, an end-to-end compression benefit, or real-world performance. Neither a visible demo nor a synthetic metric establishes adoption.

## License and release status

[Virtual60 v0.1.0](https://github.com/IceCHerenOK/Virtual60/releases/tag/v0.1.0) is the first public source release. Project-controlled material is licensed under the [Apache License 2.0](LICENSE); existing third-party notices and terms remain applicable. No third-party model weights, corpora or private assets are included. The [release smoke run](https://github.com/IceCHerenOK/Virtual60/actions/runs/50291795250) passed on Windows and Ubuntu with Python 3.10 and 3.13. It does not independently replicate the research archive.

The smoke command reproduces the CPU examples and regression checks. Historical reports distinguish metrics computed from previously saved results from model runs performed on GPU; neither is rerun by the smoke command. Do not copy closed fixtures, private results, account data, GPU artifacts or weights into outside issues or pull requests.
