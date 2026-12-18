# Research chronology: V3–V23.2

[Русская версия](EARLY_CHRONOLOGY.ru.md) · [Later chronology](CHRONOLOGY.md) · [Source and runtime boundaries](ORIGINALS.md)

These are observations from the original reports, not a fresh rerun. Report identifiers in parentheses refer to the original evidence; they do not imply those reports or their data are shipped. Lower bits per character (BPC) and perplexity are better within the same evaluation; top-1 character or token accuracy is not a conversation score. A corpus called “new” was new to that experiment; that does not prove it was unseen by a third-party teacher.

## V3–V7: early compression and matched controls

| Version | What was tested | Recorded result and boundary |
|---|---|---|
| V3 | Post-training scalar codes on 40,960 parameters (five seeds, 225 measurements). | On the 712,647-window Austen test, top-1 was 43.37% FP32, 43.34% at 40 KiB (8 bit) and 40.91% at 20 KiB (4 bit). A dense ReLU retained 43.51% FP32. Byte counts are the weight buffer, not runnable package or memory. |
| V4 | 4-bit quantization-aware training at 20 KiB, compared with dense and V3 (five seeds). | On 553,606 new Holmes windows, V3→V4 Kron improved 40.60%→41.51%, below FP32 43.14%; compressed dense was 41.29%. The <0.1 percentage-point loss target was missed. One CUDA batch kernel sped up for 8,192 windows but slowed down for one window. |
| V5 | Pair codebooks, with dictionary and indices counted (250 measurements, five seeds). | On 417,225 Shelley windows, Kron was 43.91% FP32, 43.45% at ~20 KiB and 36.13% at 10 KiB. Dense at ~20 KiB scored 43.26%; no robust architecture advantage or loss target met. |
| V6 | Shared scales and optional column reordering (480 measurements: 2 architectures × 5 seeds × 8 variants × 6 books). | The validation-chosen 20 KiB Kron variant averaged 42.88% vs 43.00% FP32. It lost 0.1269 points on 1,209,639 new Melville windows. Reordering helped one architecture on average and hurt the other in the tested group; it did not establish general benefit. |
| V7 | Improved group quantization on character models, plus first transfer to the Qwen2.5 Base 0.5B weights. | On character tests (280 measurements, seven books), Kron was 43.013% FP32 / 42.896% at 20 KiB / 40.540% at 10 KiB. On 3,072 Qwen next-token positions, teacher 36.13% vs 34.73% for the 308,868,872-byte 4-bit affine checkpoint; the 139,070,380-byte 2-bit group variant scored 0.65%. Qwen quality was measured after decoding on CPU, not direct-in-packed inference. |

## V8–V16: small-model GPU paths and architecture trials

| Version | What was tested | Recorded result and boundary |
|---|---|---|
| V8 | Direct packed GPU inference for Qwen2.5 Base 0.5B; same-cache Eager/CUDA Graph pair. | A 249,977,088-byte file yielded 32.60% / PPL 40.69 vs FP16 35.96% / 30.25 on 5 × 1,024 positions. Corrections gave 32.56% / 40.32. Warm 48-token replay reached 121.38 vs 48.35 tokens/s, excluding load and capture; not an equal-quality timing comparison with FP16. |
| V9–V10 | Within-matrix error compensation (V9), then dictionary and inter-layer correction (V10). | On 5,120 shared targets V9 scored 32.75% / PPL 36.91 and V10 33.14% / 36.30 vs FP16 35.96% / 30.25. Independent 2,048-token samples differed by version; V10's Wells sample was 33.35% vs 36.87% FP16. |
| V11 | Compact character-weight generator and a separate test of shared corrections for Qwen. | On 335,346 Wells windows, the 160 KiB generator 43.58% beat equal-file-size dense 42.10% and was effectively near 320 KiB dense 43.50%. The 249,991,640-byte Qwen variant did not improve quality on five books (33.09% vs V10 33.14%); kept V10. |
| V12 | Character transformer with generated FFN weights or routing, with same-file-size dense control. | At 435.5 KiB, dense scored 36.47% on the new Wilde test, generated 35.47%, routed 35.56%; dense also won at the matched time budget. This is not a transformer-wide compression benefit. |
| V13–V15 | Repeated single block, two alternating blocks, then a learned internal critic. | V13 used 186,656 vs V12's 445,952 file bytes, with a 32 KiB fixed KV cache in the tested setting; 100 passes did not beat five on either text. On Middlemarch, V14 four passes reached 36.05% vs V12 36.16%, slower; V15 critic dropped to 35.90%. No evidence that deliberating longer or rolling back generally improves generation. |
| V16 | Online correction cache, supplied with the true symbol after each scored prediction. | On 664,384 Austen positions the frozen 64 KiB cache reached 37.32%, updated 45.63%; empty-start updated 45.62%, and an all-continuations control 45.26%. The effect is mainly adaptation within a revealed stream. There is no feedback for future tokens during ordinary generation; transfer was not shown. |

## V17–V20: memory evidence and the cost of inference

| Version | What was tested | Recorded result and boundary |
|---|---|---|
| V17 | Persistent SQLite records with retrieval separated from copying a fictional code. | An inserted correct record yielded 48/48; no record 0/48. Live MiniLM-based retrieval produced 27/48 correct and 4/12 false matches; a normalized-key conflict could block a key, but paraphrase conflicts were not detected automatically. |
| V18 | Qwen2.5 Base 0.5B and 1.5B, 400 synthetic forced-choice questions (200 RU / 200 EN) with separate GPU timing. | 0.5B FP16 167/400, 1.5B NF4 236/400; reported observed dedicated-process GPU memory 1,335 vs 1,588 decimal MB. NF4 p95 20.52 ms missed the 15.68 ms bound. Timed outputs were 30 runs × 128 tokens from a fixed 1,920-token input; this is not free-form reasoning or a physical 2 GB card test. |
| V19 / V19.1 | Matching and verification separated from code generation on 200 known plus 200 unknown questions per version. | V19 MiniLM returned 129/200 correct and 9/200 false; hybrid 111/200 and 1/200. V19.1 feature matching returned 138/200 and 18/200. None met the 160 correct / ≤10 false targets together. |
| V19.2 | A second name per item and an optional exclusion list, evaluated on third phrasings. | One name returned 131/200 correct and 50/200 false, two names plus exclusions 127/200 and 27/200. Correct source in the raw top five on 91/100 third phrasings is reranking headroom, not 91% final accuracy. |
| V20 | Standalone engineering profile of one-token Qwen 1.5B NF4 decoding on the V18 input. | Archived means 18.62 ms warmed graph replay vs 33.25 ms eager (30 and 12 steps measured respectively). Not a separate quality experiment or a p95 threshold pass; the profiling branch was paused. |

## V21–V23.2: implicit address spaces and decisive controls

| Version | What was tested | Recorded result and boundary |
|---|---|---|
| V21 | A single code selects groups of 4–64 weights; direct, factorized and tree variants benchmarked against scalar control (65 runs). | Direct-16 shrank the six FFN matrices from 196,608 to 14,336 bytes and total file from 321,344 to 139,072 bytes vs the same-shape FP16 network. Against the 139,016-byte scalar-4 control at comparable storage, it was worse in BPC (3.1894 vs 3.1632) and p95 (155.6 vs 107.5 μs). |
| V22 | Nine input symbols plus one candidate output form a 60-bit logit address in the 64-character alphabet; trained Chain/State programs can query logits implicitly. | State 2.7843 BPC vs comparable GRU 2.7200 (five seeds, three equally weighted books). The analytic sum of squares is for logits, not softmax probabilities; the size of the address space is shared by controls and says nothing about free weights. |
| V23 | A combined Kron layer with exactly 2⁶⁰ tied entries defined by 2,560 trainable scalars. | One whole output vector and one whole matrix row, each 2³⁰ elements, were enumerated separately and matched the compact formulas. Not the entire matrix. On 923,573 windows/model across three books and five seeds, Kron 2.67305 BPC vs GRU 2.68478, a mean ~0.01174 improvement below the 0.03 gate and a paired interval crossing zero. Diag was numerically slightly better (2.67122) and faster to train. |
| V23.1 | Same five Kron checkpoints, packing only, compared with their FP32 natively decoded forms. | FP16 shrank the full weights from 162,944 to 81,472 bytes; top-1 46.4381%→46.4370%, but 0.0625% of predicted symbols changed. 4-bit packing dropped to 43.8574%. This is single-step evaluation under supplied context, not identical autoregressive samples or lower process RAM. |
| V23.2 | Same trainable parameter count (40,736), same examples and separate same-training-time comparison vs a conventional block. | On 851,181 predictions/model over three equally weighted new books and five seeds, Kron beat the block after five epochs (2.66139 vs 2.68683 BPC) but fell short of the 0.03 margin. At ~12 seconds it lost (2.72384 vs 2.67660); Diag 2.65963 vs 2.67660 had a paired interval crossing zero. No sustained superiority at both budgets. |

The archive supports the arithmetic mechanism and selected controlled effects. It does not show GPT-level ability, general model compression at preserved quality, or independent storage of a large virtual matrix.
