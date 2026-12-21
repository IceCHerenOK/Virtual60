# Changelog

Research labels are chronological experiment identifiers, not package release versions.

## Unreleased · documentation

- **[Mini v6.1 to v8](docs/research/AD18.md)** · On 403 answerable English questions, Mini v7 scored 48 exact answers, v8 scored 41 and Qwen scored 143. [Next experiment](ROADMAP.md#mini-v9).

- 2026-12-21 · Added [AD-17 comparisons](docs/research/AD17.md), per-seed aggregates and an offline arithmetic check. No change to the released models or APIs.

- Clarify the public release status and add an [up-to-date research status](docs/research/STATUS.md).

## [0.1.0](https://github.com/IceCHerenOK/Virtual60/releases/tag/v0.1.0) · 2026-12-18

- Bring together offline reference examples for structured compression, finite procedure and skill learning, one-box planning, and scoped typed memory.
- Add a CPU-only source smoke check and independent component demos. Historical GPU studies are **not** rerun by these entry points.
- Distinguish observed facts, conditional rules and plans, abstention, and revocation. Test that an invalidated procedure cannot supply a new prediction and that earlier measurements remain available.
- Capture the positive and negative outcomes, comparator sizes, evaluation denominators, and scope boundaries in the [English](docs/research/CHRONOLOGY.md) and [Russian](docs/research/CHRONOLOGY.ru.md) chronology.
- Publish the project-controlled source under Apache-2.0. Closed artifacts, model weights, unpublished traces and private services are not included.

## Historical research milestones

- **V3–V23:** early structured-weight, compressed representation, memory and retrieval experiments. The historical source archive is for inspection; it is not part of the runnable reference suite. See the [early chronology](docs/research/EARLY_CHRONOLOGY.md).
- **V24–V26:** compact representation and exact selected-coordinate experiments. Smaller independent language students did not preserve teacher quality; exact arithmetic in a constructed family is not evidence of general model compression.
- **Parallel B3–B4:** include selected historical statistics, small compact readers, and mathematical checks for inspection. This does not ship the original evaluation cohorts or rerun their results. See [the archive notes](research/parallel-b/README.md).
- **V27–V29:** equal-byte controls on real model projections. Initial method lost to scalar; a correction helped one selected projection, but next-token BPT superiority over a simple constant-bias control was not established.
- **V30–V31 / Workshop:** bounded acquisition, restart, composition and independent geometric checks. Strong histories, tables and normal cache baselines tied on important quality/call metrics; wins on reconstruction do not establish end-to-end economic gain.
- **V32.0–V32.2:** small-model reads, typed queries and independent field selection over controlled Russian questions. Latest primary gates did not pass; guarded and oracle interventions remain separate diagnostics.
