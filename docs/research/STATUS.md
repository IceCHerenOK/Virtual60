# Virtual60 research status

22 December 2026 · [English](#english) · [Русский](#русский)

## English

### 22 December · [Compact-core distillation and factual retention](COREKD-COREFACT-2026-12-22.md)

**CoreKD1 NO-GO:** ordinary continuation outperformed KD at matched incremental cost in both languages. **CoreFact teacher NO-GO:** constrained eight-choice selection improved to 194/384 EN and 204/384 RU, while open exact was 32/384 and 12/384. Correct refusal and strict paired-key gates did not pass. One teacher seed was evaluated; no student training, fresh diagnostic follow-up, or model release. Research paused at this checkpoint.

**[Mini v6.1 to v8](AD18.md)** · On 403 answerable English questions, Mini v7 scored 48 exact answers, v8 scored 41 and Qwen scored 143. [Next experiment](../../ROADMAP.md#mini-v9).

### 21 December · [Neural and statistical mixtures (AD-17)](AD17.md)

The strongest PHP baseline used the larger network with the original KN5. Expanding that index hurt both languages. Learned soft routing improved top-1 over that baseline in six of eight panels, with losses on both PHP panels. The pilot reused texts and did not match memory or latency. Next, test unseen authors and technical documents.

### 20 December: learning a filter from examples (AD-16.9d)

**NO-GO.** On synthetic length-8 sequences with two demonstrations, an unambiguous mask and a novel feature combination, the lookup control scored **642/2,229 (28.8%)**, the linear predictor **905/2,229 (40.6%)**, and the small neural network **753/2,229 (33.8%)**. The denominator pools 743 cases over three seeds, not 2,229 independent cases. The neural network lost in 11 of 12 final held-out rule-group × seed comparisons and tied in one; none cleared the preset gates. The 528-parameter linear model and 7,312-parameter network used the same examples and update counts, not equal storage or compute.

In a separate synthetic test with one known example, **1,439 of 1,806** initially ambiguous cases had an eligible extra demonstration among eight options. Candidate answers were hidden during selection; candidates sharing a feature vector with the query were excluded. On eligible cases, targeted selection resolved **53.44%**, maximum information gain **52.47%**, and uniform choice **39.89%** (averaged over eligible choices). Across all initially ambiguous cases, counting unavailable selections as unresolved, the rates were **42.58%, 41.81%, and 31.78%**. The advantage over information gain is under one percentage point and is not established as robust.


### 19 December: evidence retrieval and intent selection

The newest results separate **finding supported evidence** from **understanding which fact was requested**. They are synthetic research checks, not changes to the [v0.1.0 release](https://github.com/IceCHerenOK/Virtual60/releases/tag/v0.1.0) or new runtime features.

- **Lookup with a known field.** With the project, field and cutoff supplied in advance and a budget of eight source excerpts, an ordinary SQLite index returned the exact cited answer in **132/132** answerable synthetic cases, versus **68/132** for the most recent eight field-filtered excerpts. The comparison limits excerpts, not total storage. In a separate small test where the system had to choose the field from a colloquial Russian question, lexical search ranked the right field first in just **9/24** cases.
- **Intent-RU-01, frozen held-out evaluation: NO-GO.** One evaluation used 480 questions across 24 fictional projects. Simple rules and a lexical–MiniLM hybrid saw the same per-project field catalog and used the same evidence resolver. The hybrid improved exact answers with valid citations, but still missed most answerable questions and made more unsupported concrete claims.

| Held-out outcome | Rules | Hybrid |
| --- | ---: | ---: |
| Exact answer with valid citation, among 360 answerable questions | 63/360 | 123/360 |
| Correct clarification, among 72 ambiguous questions | 6/72 | 7/72 |
| Unsupported concrete answers, among 120 ambiguous or unanswerable questions | 5/120 | 26/120 |
| Cited revoked, future or wrong-project evidence | 0/480 | 0/480 |

The strict answer gain was **+16.67 percentage points** (95% paired bootstrap interval across projects: **+11.67 to +21.94 points**). The hybrid nevertheless failed the predeclared absolute quality, clarification and unsupported-answer gates. The absence of forbidden citations does not mean the answers were safe: a valid source can support the wrong field. Before evaluation, independent readers flagged 12 formulations; only those question texts were amended, with labels and quotas unchanged, and the changed cases were rechecked blind. No parameters were retuned on the held-out results.

**Decision:** keep deterministic resolution and explicit field selection; neither selector is suitable for unattended answers. The next research question is whether a small number of confirmed examples helps on new projects more than ordinary retrieval over the *same* examples. This is planned, not a result.

Only aggregate results are reported here. The private evaluation fixtures, per-question outputs, and pretrained model weights are not part of this repository. The public smoke suite does not reproduce these metrics.

## Русский

### 22 декабря · [Дистилляция компактного ядра и запоминание фактов](COREKD-COREFACT-2026-12-22.md#русский)

**CoreKD1 NO-GO:** при равном вычислительном бюджете обычное обучение выиграло у переноса знаний. **CoreFact NO-GO:** выбор из восьми вариантов улучшился до 194/384 EN и 204/384 RU, но свободные точные ответы — лишь 32/384 и 12/384. Пороги отказа и парного предпочтения не пройдены. Проверили одну инициализацию учителя; ученика не обучали, модель не выпускали. Исследования приостановлены.

**[Mini v6.1–v8](AD18.md)** · На 403 английских вопросах с ответом в тексте Mini v7 дала 48 точных ответов, v8 — 41, Qwen — 143. [План Mini v9](../../ROADMAP.md#mini-v9).

### 21 декабря · [Нейросеть и статистические словари (AD-17)](AD17.md)

На PHP лучший результат дала увеличенная сеть с исходным KN5. Расширение словаря ухудшило результат на обоих языках. Нейросетевое смешивание четырёх прогнозов улучшило точность в шести из восьми проверок, но снизило её в обеих проверках PHP. Тексты использовались повторно, память и задержка различались или не измерялись. Дальше проверим новых авторов и технические документы.

### 20 декабря: вывод фильтра по примерам (AD-16.9d)

**NO-GO.** На синтетических последовательностях длиной 8 с двумя демонстрациями, однозначной маской и новой комбинацией признаков табличный метод набрал **642/2 229 (28,8%)**, линейная модель **905/2 229 (40,6%)**, небольшая нейросеть **753/2 229 (33,8%)**. Это 743 случая на каждую из трёх инициализаций, а не 2 229 независимых случаев. Нейросеть проиграла линейной модели в 11 из 12 финальных сравнений по группам правил и инициализациям и один раз сыграла вничью. Ни одно сравнение не прошло пороги. У моделей 528 и 7 312 параметров соответственно; одинаковыми были примеры и число обновлений, а не память и вычислительный бюджет.

В отдельном опыте из **1 806** изначально неоднозначных случаев подходящий дополнительный пример нашёлся в **1 439**. При выборе из восьми вариантов ответы были скрыты; примеры, делившие хотя бы один вектор признаков с запросом, исключались. Среди случаев с доступным выбором целевой метод разрешил **53,44%**, максимум информационного выигрыша **52,47%**, случайный выбор в среднем **39,89%**. Если учитывать и случаи без подходящих вариантов, это **42,58%, 41,81% и 31,78%**. Преимущество над информационным выигрышем меньше одного процентного пункта, его устойчивость не подтверждена.


### 19 декабря: поиск доказательств и выбор поля

Последние проверки разделяют две задачи: **найти подтверждение** и **понять, какой факт попросили**. Это исследования на вымышленных проектах, а не новые функции [публичного выпуска v0.1.0](https://github.com/IceCHerenOK/Virtual60/releases/tag/v0.1.0).

- **Поиск по заранее известному полю.** Если проект, поле и момент отсечения заданы, при лимите в восемь фрагментов источников обычный индекс SQLite вернул точный ответ с цитатой в **132 из 132** случаев против **68 из 132** у последних восьми фрагментов по этому полю. Ограничение относится к числу фрагментов, а не ко всей памяти. В отдельной небольшой проверке разговорных вопросов лексический поиск ставил нужное поле первым лишь в **9 из 24** случаев.
- **Intent-RU-01, закрытая проверка: NO-GO.** Один прогон на 480 вопросах по 24 вымышленным проектам. Простые правила и гибрид лексического поиска с MiniLM получили один и тот же каталог полей и использовали общий механизм проверки источника. Гибрид чаще давал точный ответ, но пропустил большинство отвечаемых вопросов и чаще выдавал конкретику без достаточных оснований.

| Результат закрытой проверки | Правила | Гибрид |
| --- | ---: | ---: |
| Точный ответ с корректным источником из 360 отвечаемых вопросов | 63/360 | 123/360 |
| Точное уточнение из 72 неоднозначных случаев | 6/72 | 7/72 |
| Неподтверждённая конкретика в 120 неоднозначных или неотвечаемых случаях | 5/120 | 26/120 |
| Ссылки на отозванные, будущие или чужие записи | 0/480 | 0/480 |

Выигрыш в точных ответах составил **16,67 п.п.** (95%-й парный бутстрэп-интервал по проектам: **от 11,67 до 21,94 п.п.**). Но гибрид не прошёл заранее заданные пороги точности, уточнений и ложной конкретики. Даже допустимый источник может подтверждать не то поле. Независимые проверяющие до прогона заметили проблемы в 12 вопросах: исправили только формулировки, сохранили метки и квоты и проверили правки вслепую. Подстройки по результатам закрытого прогона не было.

**Решение:** сохраняем детерминированную проверку источников и явный выбор поля. Ни один из двух методов пока не подходит для самостоятельных ответов. Дальше проверим, помогают ли несколько подтверждённых примеров на новых проектах сильнее обычного поиска по *тем же* примерам. Это план, не результат.

Здесь приведены только сводные показатели. Закрытые задания, ответы по отдельным вопросам и веса модели в репозиторий не входят. Офлайн-тесты публичного выпуска эти метрики не воспроизводят.
