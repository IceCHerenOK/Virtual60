# Historical sources versus runnable examples

[Русская версия](ORIGINALS.ru.md) · [Early chronology: V3–V23.2](EARLY_CHRONOLOGY.md) · [Later chronology: V24–V32.2](CHRONOLOGY.md)

Virtual60 has two separate layers. **Reference examples** are intentionally short, reviewed, synthetic and runnable offline. **Historical research sources**, when admitted to a candidate, preserve original methods for inspection. Historical files are not supported entry points, not included in the documented CPU smoke or package, and not a promise that a complete experiment can be reconstructed from this checkout.

| Layer | Runtime and prerequisites | What is established |
|---|---|---|
| Offline reference packages (`compression/`, `cognitive/`, `typed_memory/`) | Python **3.10+**, standard library, CPU, synthetic inputs. No runtime install, pretrained weights or network for the documented source check; this is not a promise about a packaging build. | See the [root README](../../README.md) for the actual check. Running it tests the included examples, not the papers or archived experiments. |
| V3–V6: early character models and codecs | Original training/evaluation relied on separate corpora and earlier checkpoints, Python with NumPy/PyTorch; native checks used CUDA and a Windows toolchain. | Qualities and tradeoffs in the early chronology are reported historical measurements, not inferred from source sizes. |
| V7–V16: small-model compression and character architectures | Many originals depend on specific PyTorch/NumPy, Transformers and later CUDA/Numba versions; some require a native DLL, private evaluation inputs, inherited weights or a tokenizer. The V7 Qwen evaluation ran on CPU; V8–V11 also measured specific GPU paths. | Do not assume one lockfile, a general Python minimum, platform portability, or availability of those inputs. |
| V17–V20: memory, Qwen comparisons and profiling | Historical memory used SQLite plus Qwen or an ONNX/MiniLM encoder in some arms. V18–V20 latency or profiling used GPU software; a CPU replay of retrieval is not end-to-end CUDA timing. | Public deterministic reference events are not those benchmarks or a neural inference stack. |
| V21–V29: structured operators, compression and teacher studies | Original experiments range from pure arithmetic to Python/NumPy/PyTorch, compiled CUDA or curated GPU evaluators with particular teacher, tokenizer, corpus and codecs. | Source inspection is useful, but cannot recreate absent artifacts or establish a matched-hardware comparison. |
| V30–V32.2: procedure learning, Workshop and typed memory | The finite experiments used tightly specified inputs; some V32 generations additionally required local or hosted model files and inference. | Reference demos exercise only selected mechanisms. Language accuracy, generality and real-operation readiness are not certified by the offline suite. |

Historical files use a separate `research/` namespace when admitted. Use the actual directory and approved manifest to determine coverage; the chronology spans experiments for which a complete source or input set may not be present. Only admitted files are in the historical tree. It is intentionally possible to see an algorithm, parser, or test in isolation without its original transitive dependency closure. A missing dependency, fixture, artifact, or runtime is **not** a setup instruction. We do not provide commands for unreviewed archive paths. Private prompts, held-out labels, personal/account data, model weights, binary GPU artifacts, generated results and raw reports are not intended for this candidate unless explicitly attested in a separately approved release scope.

## Reading the evidence

- A virtual address space or an implicit table does not count as independently trainable storage. Report file bytes, allocator memory and full-process memory separately.
- A score is tied to its metric, benchmark and controls. Cross-version percentages may have different tokens, books, windows, settings and denominators. They are not a leaderboard.
- A deterministic resolver can prove what follows from supplied typed events. It does not show that a model can reliably extract those events from a natural-language request.
- A manifest records staged source and its reviewer status, not code ownership or redistribution rights. A model or corpus reference is not permission to redistribute that item. No hosted CI or public adoption is implied.
