"""V32.2 public field vocabulary and independent lexical baselines.

No benchmark questions, hidden labels, model outputs or world state are used.
The same public definitions can be displayed to a model or another baseline.
"""
from collections import Counter
from itertools import islice
import math
import re
import unicodedata


DESCRIPTIONS = {
    "код упаковки": (
        "Идентификатор отдельной физической упаковки: коробки, тары или "
        "контейнера, в котором находятся товары."
    ),
    "обозначение партии": (
        "Общее обозначение группы изделий, изготовленных одной производственной "
        "партией или относящихся к одному выпуску (лоту)."
    ),
    "цветовой маркер": (
        "Метка, которая передаёт цвет или оттенок предмета: код окраски "
        "или буквенно-цифровое обозначение цвета."
    ),
    "серийный номер изделия": (
        "Заводской идентификатор конкретного экземпляра изделия; различает "
        "физические единицы одной модели."
    ),
    "код ячейки хранения": (
        "Адрес позиции на складе, где лежит товар: номер ячейки, полки "
        "или секции стеллажа."
    ),
    "код отгрузки": (
        "Идентификатор операции выдачи груза и передачи его в доставку: "
        "обозначение отдельной отгрузки или отправления."
    ),
}

# A phrase can anchor an intent without a canonical spelling. Unigrams are
# weaker evidence; if two fields match at the strongest tier, abstain.
SYNONYMS = {
    "код упаковки": (
        "номер упаковки", "упаковочный идентификатор", "идентификатор упаковки",
        "маркировка тары", "номер коробки", "код коробки", "бирка коробки",
        "код контейнера", "этикетка упаковки", "упаковка", "коробка", "тара",
        "обёртка", "контейнер",
    ),
    "обозначение партии": (
        "номер партии", "код партии", "маркировка партии", "номер лота",
        "производственный лот", "код производственного выпуска",
        "серия выпуска", "номер серии выпуска", "партия", "лот", "батч",
    ),
    "цветовой маркер": (
        "цветовой код", "обозначение цвета", "код окраски", "цветная отметка",
        "отметка цветом", "цветовая маркировка", "идентификатор цвета",
        "цвет метки", "код оттенка", "цвет", "оттенок", "окраска",
    ),
    "серийный номер изделия": (
        "серийный номер", "заводской номер", "индивидуальный номер",
        "номер экземпляра", "идентификатор экземпляра", "номер единицы товара",
        "серийная маркировка", "серийник", "serial number", "s/n", "с/н",
        "серийный", "экземпляр",
    ),
    "код ячейки хранения": (
        "код ячейки", "складская ячейка", "складской адрес", "место хранения",
        "адрес хранения", "номер ячейки", "адрес полки", "позиция на стеллаже",
        "номер полки", "ячейка", "полка", "стеллаж",
    ),
    "код отгрузки": (
        "код отправки", "номер отправления", "идентификатор отправления",
        "отгрузочный код", "номер отгрузки", "номер отправки",
        "идентификатор отгрузки", "код выдачи груза", "отгрузка",
        "отправление", "отправка",
    ),
}


_WORD = re.compile(r"[а-яa-z0-9]+")
# Transparent roots scoped to the logistics lexicon: consolidate Russian
# inflections and common adjective/noun derivations rather than guess a lemma
# for arbitrary words. Order is longest/specific before short overlaps.
_ROOT_PATTERNS = (
    ("упаков", r"упаков(?:к|оч|ыв)"),
    ("короб", r"короб(?:к|оч|ок|[аеиуя]|$)"),
    ("тар", r"тар(?:а|ы|е|у|ой|ою|ам|ами|ах|ный|н[а-я]+)?$"),
    ("оберт", r"оберт(?:к|оч)"),
    ("контейнер", r"контейнер"),
    ("парти", r"парти(?:я|и|ю|ей|ею|й|ям|ями|ях|онн[а-я]+)$"),
    ("лот", r"лот(?:а|у|ом|е|ы|ов|ам|ами|ах)?$"),
    ("батч", r"батч"),
    ("производ", r"производ(?:ствен|ств|ит|ил)"),
    ("выпуск", r"выпуск"),
    ("сери", r"сери(?:я|и|ю|ей|ею|й|ям|ями|ях)$"),
    ("цвет", r"цвет(?:а|у|ом|е|ы|ов|ам|ами|ах|ов[а-я]+|н[а-я]+)?$"),
    ("оттен", r"оттен(?:ок|к|оч)"),
    ("окрас", r"окрас"),
    ("серийн", r"серийн"),
    ("заводск", r"заводск"),
    ("индивидуальн", r"индивидуальн"),
    ("экземпляр", r"экземпляр"),
    ("издел", r"издели"),
    ("единиц", r"единиц"),
    ("ячейк", r"(?:ячейк|ячеек|ячееч)"),
    ("хран", r"хран(?:ен|ил|ит|ящ|и)"),
    ("склад", r"склад"),
    ("стеллаж", r"стеллаж"),
    ("полк", r"(?:полк[ауией]|полок|полоч|полка|полками|полках|полкам)$"),
    ("секци", r"секци"),
    ("адрес", r"адрес"),
    ("отгруз", r"отгруз"),
    ("отправк", r"отправ(?:к|оч)"),
    ("отправлен", r"отправлени"),
    ("выдач", r"выдач"),
    ("достав", r"доставк"),
    ("передач", r"передач"),
    ("груз", r"груз"),
    ("идентификатор", r"идентификатор"),
    ("маркиров", r"маркиров"),
    ("маркер", r"маркер"),
    ("обознач", r"обознач"),
    ("метк", r"мет(?:к|ок|оч)"),
    ("бирк", r"бир(?:к|ок)"),
    ("этикет", r"этикет"),
    ("отмет", r"отмет"),
    ("номер", r"номер"),
    ("код", r"код(?:а|у|ом|е|ы|ов|ам|ами|ах|ов[а-я]+)?$"),
    ("мест", r"мест(?:о|а|у|ом|е|ам|ами|ах)?$"),
    ("позици", r"позици"),
    ("товар", r"товар"),
)
_ROOTS = tuple((normalized, re.compile(pattern)) for normalized, pattern in _ROOT_PATTERNS)

# Ordinary question/function words and identifiers used for many fields.
# They are left available to exact phrase matching, but cannot alone give a
# positive BM25 score. In particular "что за номер?" is not an intent.
_STOP = frozenset("""
    а без б был была было в во где да для до его ее если есть же за здесь и из
    или их к как какая какие каким какое какой кому ли мне на надо нам не него
    нее нет но ну о об оно от по под пожалуйста при про с со то тут у уже что
    чтобы это этот эта этих является записан записано записали указан указано
    узнать скажи какой нужно нужен посмотри код номер обознач идентификатор
    маркиров маркер метк отмет бирк этикет товар издел знач значение данные
    информация поле запись журнал карточка предмет физический отдельный один
    одна находятся операция группа
""".split())
_MAX_QUESTION = 12_000


def _word_root(word):
    for base, pattern in _ROOTS:
        if pattern.match(word):
            return base
    return word


def _tokens(text):
    text = unicodedata.normalize("NFC", text).casefold().replace("ё", "е")
    return tuple(_word_root(word) for word in _WORD.findall(text))


def _lexical(tokens):
    return tuple(term for term in tokens if len(term) > 1 and not term.isdigit() and term not in _STOP)


def _candidate_fields(fields):
    if isinstance(fields, (str, bytes)):
        return ()
    try:
        labels = tuple(islice(iter(fields), len(DESCRIPTIONS) + 1))
    except TypeError:
        return ()
    if (len(labels) > len(DESCRIPTIONS) or
            not all(type(label) is str and label in DESCRIPTIONS for label in labels) or
            len(set(labels)) != len(labels)):
        return ()
    return tuple(sorted(labels))


def _question(question):
    return _tokens(question) if type(question) is str and len(question) <= _MAX_QUESTION else ()


_PHRASES = {
    label: frozenset(_tokens(phrase) for phrase in (label, *SYNONYMS[label]))
    for label in DESCRIPTIONS
}
_DOCUMENTS = {
    label: Counter(_lexical(_tokens(" ".join((label, DESCRIPTIONS[label], *SYNONYMS[label])))))
    for label in DESCRIPTIONS
}
_LENGTHS = {label: sum(terms.values()) for label, terms in _DOCUMENTS.items()}


def _intensity(terms, phrases):
    # Stable and repetition-insensitive. Multi-token anchors are stronger
    # than a single noun, but a long phrase cannot win by beating a second
    # equally explicit phrase on spelling length.
    strength = 0
    for phrase in phrases:
        size = len(phrase)
        tier = min(size, 2)
        if tier <= strength:
            continue
        if any(terms[i:i+size] == phrase for i in range(len(terms)-size+1)):
            strength = tier
    return strength


def choose_synonym(question, fields):
    """Choose one unambiguous exact inflection-normalized phrase match."""
    terms, labels = _question(question), _candidate_fields(fields)
    if not terms or not labels:
        return None
    ranked = [(label, _intensity(terms, _PHRASES[label])) for label in labels]
    best = max(score for _, score in ranked)
    tied = [label for label, score in ranked if score == best]
    return tied[0] if best > 0 and len(tied) == 1 else None


def choose_bm25(question, fields):
    """BM25 (k1=1.2, b=0.75) over public definitions and aliases.

    Each unique query term is counted once. Tied or zero scores abstain.
    An equally valid unrelated choice is not broken by input list order.
    """
    query = tuple(sorted(set(_lexical(_question(question)))))
    labels = _candidate_fields(fields)
    n = len(labels)
    if not query or not n:
        return None
    mean_length = sum(_LENGTHS[label] for label in labels) / n
    k1, b = 1.2, 0.75
    df = {term: sum(term in _DOCUMENTS[label] for label in labels) for term in query}
    idf = {term: math.log1p((n-count+0.5)/(count+0.5)) for term, count in df.items() if count}
    ranked = []
    for label in labels:
        counts = _DOCUMENTS[label]
        norm = k1*(1-b+b*_LENGTHS[label]/mean_length)
        score = math.fsum(
            idf[term]*counts[term]*(k1+1)/(counts[term]+norm)
            for term in idf if counts[term]
        )
        ranked.append((label, score))
    best = max(score for _, score in ranked)
    tied = [label for label, score in ranked if math.isclose(score, best, rel_tol=0, abs_tol=1e-12)]
    return tied[0] if best > 0 and len(tied) == 1 else None

