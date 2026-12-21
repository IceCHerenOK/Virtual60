# Virtual60 roadmap

**Status: private release candidate.** This roadmap describes proposed work, not a release date or a claim that the original experiments are supported.

| Stage | Deliverable | Exit condition |
|---|---|---|
| 1. Preserve and review | Keep the small offline runnable reference separate from the historical research sources. Record inclusion, omissions, provenance, dependencies and reproduction status. | A file manifest matches the candidate. A clean CPU smoke runs without installs, weights or a network. Unverified originals are not in the supported entry points. |
| 2. Make contributions easy to test | Add small synthetic fixtures for evidence scope, restart integrity, refusal and compact arithmetic. Document the controls and identify an owner for each reviewed component. | A new contributor can execute a bounded reference test from a clean checkout and interpret the expected output and failure without historical artifacts. |
| 3. Reproduce one useful claim at a time | Start with an equal-budget compressed operation or a deterministic evidence-selection case. Declare the baseline, budgets and criteria before evaluating fresh cases. | Report all arms and denominators, including refusals and misses; measure stored bytes, process RAM, latency and external calls separately where applicable. Keep negative outcomes. |

Historical GPU reproduction, natural-language extraction, unbounded tool use and downstream whole-system savings are **not promised** by these stages. Keep future evaluation inputs out of the runnable examples. Treat accuracy gains on one synthetic family as a hypothesis for new data, not evidence of arbitrary transfer.

Before a public release, obtain a file-level rights and provenance decision, confirm that no closed data or artifacts are included, and rerun checks on the exact candidate. Keep a documented exclusion when permissions or reproducibility cannot be established. See the [source guide](docs/research/ORIGINALS.md), [early results](docs/research/EARLY_CHRONOLOGY.md), and [later results](docs/research/CHRONOLOGY.md).

## Mini v9

[Previous evidence](docs/research/AD18.md) · Proposed evaluation, no v9 result yet.

1. Keep Mini v7 and v8 frozen. Save both the proposed answer and the final decision. Measure how often the filter discards a correct span.
2. Separate calibration from evaluation by source document. Include questions with and without evidence. Use the old 403 questions for diagnostics only. Freeze thresholds on calibration before scoring.
3. Compare a simple recalibrated threshold, a learned decision using links, a matched version without links, both frozen models and Qwen2.5-1.5B-Instruct with the same passages.
4. Require more correct answers at no higher false-answer rate on unsupported questions. Report counts, answerable refusals, coverage, exact match, word F1 and paired document intervals. Treat uncertain improvements as inconclusive.
5. Cap unpacked Mini code and weights at 1,500,000 bytes. Account for runtime memory and latency separately. Keep training private. Verify model bytes and replay predictions before recommending a change.
