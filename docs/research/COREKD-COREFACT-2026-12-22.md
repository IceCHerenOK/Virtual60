# Compact neural core: language prediction and factual retention (22 Dec 2026)

[Research status](STATUS.md) · [Project statement](../../README.md) · [Русский](#русский)

**Research checkpoint, not a model release.** Reports below summarize completed private GPU evaluations and separately verified data preparation. Raw checkpoints, corpora, individual generated answers and closed evaluation archives are not distributed. The reference CPU smoke suite does not reproduce these historical runs. BPT, exact-answer accuracy, confidence, and computational cost are different measures. No result establishes 3B or GPT equivalence.

## English

### Language modeling and equal-cost distillation

A wider training corpus improved our own small dense decoder at the same update count (CAL2, 3 initializations, two model sizes and two curricula; 12 trainings). The larger model has 10,497,792 parameters and the smaller 1,553,280. With 2,048 updates and 4,194,304 target exposures per training, the prior small-corpus large model scored 10.33144/10.07843 BPT (EN/RU); expanded-corpus large model 7.26731/7.35774; expanded-corpus small model 7.58387/7.65455. Corpus diversity and size changed together. These are scoped language-prediction results, not general intelligence.

The CAL5 external bag-of-token-count cache did not demonstrate an advantage over an ordinary recency cache on 12 new authors. For the small model, gain over recency was about +0.00040 BPT in English and −0.00025 in Russian, effectively indistinguishable at this scale. This particular cache direction is closed, not every form of external memory.

**CoreKD1: NO-GO.** We compared continuing the 1.55M decoder using ordinary cross-entropy (A), cross-entropy plus teacher KL at the same 512 updates (B), and ordinary cross-entropy with additional updates at matched measured incremental cost (C). The frozen teacher was the 10.5M model. A 3-pair timing pilot gave a median B/A ratio of 1.95214; C was fixed to 1,000 updates *before scoring*. Teacher forward was included in B's cost. The comparison used 12 previously seen diagnostic authors (six per language), three seeds, 180 model/author rows with 192 scored positions each; these are repeated measurements, not independent samples.

| Language | Initial small | Teacher | A: CE | B: KD | C: equal-cost CE | C − B (positive favors KD) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| English | 7.66223 | 7.31006 | 7.61961 | 7.58768 | 7.55838 | −0.02930 |
| Russian | 7.81882 | 7.57900 | 7.79554 | 7.75780 | 7.74935 | −0.00845 |

B/C measured training-time ratios were 1.04330, 1.03272 and 1.07109; all matched the prespecified ±15% tolerance. The paired author-bootstrap interval for C − B is [−0.04531, −0.01530] in English and [−0.02248, +0.00471] in Russian. B improved over same-update A but lost to equal-cost C on both aggregate languages; the ≥0.1 BPT benefit gate failed. An independent fresh-author panel was prepared but not scored. No fresh-test or general distillation claim is made. The already trained teacher's original cost is separate from this incremental comparison.

### CoreFact: factual knowledge in weights

**Teacher diagnostic: NO-GO, with partial evidence of learned binding.** The 10.5M checkpoint was continued in two counterfactual worlds from identical initial weights, each with 640 synthetic statements and QA/unknown-training examples, exactly 1,024 updates × 16 examples, 401,396 valid target tokens in each world. The two worlds assign different arbitrary codes to the same entity and relation, while preserving frequencies and token lengths. Forty-eight known entities appeared in training only as declarative statements, while sixteen known entities also received a QA-format example; the groups are evaluated separately. Unknown-test identities were absent from training. No external evidence was provided at inference.

The full data design spans three seeds, with 4,224 test prompt variants and 1,152 query-only student prompts. The exact codec audit verified 52,224 candidate encodings plus 5,376 UNKNOWN encodings, equal paired token lengths, and stable token boundaries across the frozen templates. **Only one teacher seed (two worlds) was trained and evaluated:** 1,664 rows per baseline/trained model, including 256 QA-format comparator rows. The primary known group below consists of 384 prompt views and 192 paired world comparisons per language, clustered by 48 entities; they are not 384 independent facts.

| Primary statement-only group | English, baseline → trained | Russian, baseline → trained |
| --- | ---: | ---: |
| Free exact answer | 0/384 → 32/384 (8.3%) | 0/384 → 12/384 (3.1%) |
| Correct among eight equal-length candidate strings | 48/384 → 194/384 (50.5%) | 48/384 → 204/384 (53.1%) |
| Strict correct-over-swapped likelihood preference in **both** worlds | 0/192 → 111/192 (57.8%) | 0/192 → 115/192 (59.9%) |
| Exact free answer in both worlds | 0/192 → 1/192 | 0/192 → 0/192 |
| Invalid output after training | 337/384 | 366/384 |

The pretrained baseline used the same predictions in both worlds, so it could not strictly prefer each world's assigned key. The paired entity-bootstrap intervals for trained strict preference were 51.0–64.6% EN and 54.7–65.1% RU. The preregistered gates were ≥60% free exact, ≥75% eight-choice, ≥70% paired preference, and ≤10% failed exact refusal for *each* negative category and language. The model failed every required language-level gate. Exact UNKNOWN refusal for truly unknown entities was 0/128 EN and 1/128 RU; for wrong-relation questions it was 0/192 in both languages. Counts include malformed/unterminated responses as failed refusal, not necessarily assertions of fact. The QA-format comparison scored 15/128 and 3/128 open exact, 72/128 and 75/128 closed-choice, EN and RU respectively. Two-world paired strict preference there was 36/64 in each language.

The constrained probe changed considerably from its cold baseline, indicating learned sensitivity to assigned values, but almost none of the paired free answers were correct. This is neither reliable recall nor safe refusal. No 1.55M student was trained in this stage. Other seeds and proposed recitation probes were not run.

### Decision

Retain the negative results. Do not equate higher token probability or constrained choice with reliable knowledge. A future study may separate verbatim recitation from extracting facts under new wording, and compare varied factual expressions against duplicated statements at equal cost on independent entities. Only if the teacher meets a fixed factual gate should teacher-generated soft versus hard targets be compared with direct CE, matching total teacher plus student work and fact exposure. This is an unexecuted research direction. The project is paused at this checkpoint, not released as a new model.

Relevant methodological references: [Distillation Scaling Laws (ICML 2025)](https://proceedings.mlr.press/v267/busbridge25a.html), [Knowledge Storage and Extraction (ICML 2024)](https://proceedings.mlr.press/v235/allen-zhu24a.html). Their results do not prove that the same effects hold for these small cores.

## Русский

**Контрольная точка 22 декабря 2026 года.** Публичный выпуск не менялся. Исследуются собственные модели 10,5 млн и 1,55 млн параметров, а не модель уровня 3B или GPT. Оценки BPT не равны интеллекту.

- CAL2: расширение обучающего корпуса при том же числе обновлений существенно снизило BPT. В CAL5 простой внешний кеш частот не превзошёл обычный кеш недавних токенов на новых авторах.
- **CoreKD1 — NO-GO**. При равном измеренном вычислительном бюджете обычное дообучение C оказалось лучше переноса распределения B (английский B 7,58768 против C 7,55838; русский B 7,75780 против C 7,74935). Перенос выигрывает у A при том же количестве обновлений, но не при равной стоимости. Сравнение на уже известных диагностических авторах; новый независимый набор не оценивали после провала порога.
- **CoreFact — NO-GO на этапе учителя.** В двух мирах одинаковые сущности имеют разные произвольные коды. На новых формулировках по 48 сущностям, сведения о которых при обучении давались только как утверждения, собственный учитель заметно повысил вероятность соответствующего миру ответа. Но свободный точный ответ получился лишь в 32/384 (EN) и 12/384 (RU); выбор из восьми кодов — 194/384 и 204/384; строгий парный перевес своего ключа в обоих мирах — 111/192 и 115/192. В обоих мирах правильный свободный ответ — 1/192 и 0/192. Отказ UNKNOWN почти всегда отсутствует. Это частичный сигнал усвоения связи в весах, не надёжное извлечение и не безопасное знание. Обучение ученика не запускалось.

**Что проверять при возобновлении:** отличить воспроизведение дословной обучающей фразы от извлечения факта в новом вопросе; отдельным сравнением проверить разнообразие изложений при равных затратах. Сохранять независимые сущности, парный тест переставленных ключей и контроль неизвестных/неверных полей. Не менять пороги после результата и не смешивать данные с разным доступом к ответу. Исследования приостановлены на этой точке.

Веса, корпуса, отдельные ответы и приватные архивы не публикуются. Таблицы выше представляют проверенные сводные показатели, не воспроизведение публичными CPU-примерами.
