"""V32.1: parse an LLM's projected memory query, then replay typed events.

The parser accepts only a supplied public inventory, not gold answers. The
resolver uses no model, prompt text, fuzzy matching, filesystem or network.
"""
from collections import defaultdict
from itertools import islice
import json

UNKNOWN = "UNKNOWN"
SCOPE_FIELDS = ("project", "entity", "field")
QUERY_KEYS = frozenset((*SCOPE_FIELDS, "intent", "time"))
EVENT_KEYS = frozenset((*SCOPE_FIELDS, "id", "time", "kind", "value"))
FIELD_INVENTORY = {'project': 'projects', 'entity': 'entities', 'field': 'fields', 'intent': 'intents'}
INVENTORY_KEYS = (*FIELD_INVENTORY.values(), 'times')
KINDS = frozenset(("confirm", "replace", "revoke", "propose"))
MAX_QUERY_CHARS = 2048
MAX_EVENTS = 8192
_JSON_WHITESPACE = " \t\r\n"


def _label(value):
    return type(value) is str and bool(value.strip())


def _query_shape(query):
    if (type(query) is not dict or set(query) != QUERY_KEYS
            or not all(_label(query[field]) for field in SCOPE_FIELDS)
            or type(query["intent"]) is not str):
        return False
    intent, time = query["intent"], query["time"]
    return ((intent == "current" and time is None)
            or (intent == "asof" and type(time) is int))


def _no_duplicates(pairs):
    mapping = {}
    for key, value in pairs:
        if key in mapping:
            raise ValueError("duplicate JSON key")
        mapping[key] = value
    return mapping


def _no_constants(_token):
    raise ValueError("non-JSON constant")


def parse_query(raw, inventory):
    """Return one exact allowed query. UNKNOWN and bad data both return None.

    Only JSON whitespace around the whole value is accepted. No extracting,
    normalization, guessing timestamps, fuzzy aliases or default scope. The
    runner can classify a literal UNKNOWN separately from malformed output.
    """
    if type(raw) is not str or len(raw) > MAX_QUERY_CHARS or type(inventory) is not dict:
        return None
    if not all(type(inventory.get(key)) in (list, tuple, set, frozenset)
               for key in INVENTORY_KEYS):
        return None
    literal = raw.strip(_JSON_WHITESPACE)
    if literal == UNKNOWN:
        return None
    try:
        query = json.loads(literal, object_pairs_hook=_no_duplicates,
                           parse_constant=_no_constants)
    except (ValueError, RecursionError):
        return None
    if not _query_shape(query):
        return None
    for field, allowed in FIELD_INVENTORY.items():
        if not any(type(item) is str and item == query[field] for item in inventory[allowed]):
            return None
    if query["intent"] == "asof" and not any(
            type(item) is int and query["time"] == item for item in inventory["times"]):
        return None
    return query


def resolve(query, events):
    """Return the sole supported value in scope, or UNKNOWN.

    Reorder by time, with an inclusive as-of barrier and no hidden tie break.
    Replacement and revocation start new epochs, never revive old values.
    Explicitly confirmed evidence inside an epoch is not overwritten by a
    proposal or another competing confirmation. A later unambiguous barrier
    may resolve contradictions. A new confirm after a revoke is new evidence.
    """
    if not _query_shape(query):
        return UNKNOWN
    scope = tuple(query[field] for field in SCOPE_FIELDS)
    cutoff = query["time"]
    try:
        iterator = iter(events)
    except TypeError:
        return UNKNOWN
    ticks = defaultdict(list)
    used = set()
    for i, row in enumerate(islice(iterator, MAX_EVENTS+1)):
        if (i == MAX_EVENTS or type(row) is not dict
                or not all(_label(row.get(field)) for field in SCOPE_FIELDS)):
            return UNKNOWN
        if tuple(row[field] for field in SCOPE_FIELDS) != scope:
            continue
        time = row.get("time")
        if type(time) is not int:
            return UNKNOWN
        if cutoff is not None and time > cutoff:
            continue
        if not EVENT_KEYS.issubset(row):
            return UNKNOWN
        ident, kind, value = row["id"], row["kind"], row["value"]
        if (not _label(ident) or ident in used or type(kind) is not str
                or kind not in KINDS or (value is not None and not _label(value))
                or (kind in ("confirm", "replace") and value in (None, UNKNOWN))):
            return UNKNOWN
        used.add(ident)
        if kind != "propose":
            ticks[time].append((kind, value))
    support = set()
    conflict = False
    for time in sorted(ticks):
        layer = ticks[time]
        positives = {value for kind, value in layer if kind in ("confirm", "replace")}
        has_revoke = any(kind == "revoke" for kind, _ in layer)
        has_replace = any(kind == "replace" for kind, _ in layer)
        if len(positives) > 1 or (has_revoke and positives):
            conflict = True
        elif has_revoke or has_replace:
            support = positives
            conflict = False
        else:
            support.update(positives)
            conflict |= len(support) > 1
    return next(iter(support)) if not conflict and len(support) == 1 else UNKNOWN

