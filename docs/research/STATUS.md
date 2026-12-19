# Virtual60 research status

19 December 2026 · [English](#english) · [Русский](#русский)

## English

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
