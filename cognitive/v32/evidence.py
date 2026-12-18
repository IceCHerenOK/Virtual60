"""V32.0 evidence-only packing order. No model, truth store, or file access.

Only rank() sees question + historical literal text. It never uses an event
kind, value, ID spelling, entity, project, field, or gold in a score. A
separately supplied oracle excerpt list is used only by the diagnostic arm.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from math import log1p
import re
from unicodedata import normalize

ARMS = ("context", "retrieval", "structured", "oracle", "none", "symbolic")
_TOKEN = re.compile(r"[^\W_]+(?:-[^\W_]+)*", re.UNICODE)
_KIND = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,31}", re.ASCII)
_RRF_K = 24
_K1, _B = 1.2, 0.75


def _text(event):
    if not isinstance(event, Mapping):
        raise ValueError("event must be a mapping")
    value = event.get("text")
    if type(value) is not str:
        raise ValueError("event text must be literal unicode")
    return value


def _words(text):
    if type(text) is not str:
        raise ValueError("expected text")
    return tuple(_TOKEN.findall(normalize("NFKC", text).casefold().replace("ё","е")))


def _chars(tokens):
    features = []
    for token in tokens:
        # Boundaries preserve short names and weaken cross-word collisions.
        value = "^"+token+"$"
        if len(value) < 3:
            features.append(value)
            continue
        for n in (3,4):
            features.extend(value[i:i+n] for i in range(len(value)-n+1))
    return features


def _bm25(query, documents):
    """Smoothed BM25 with clipped query TF and corpus-local IDF."""
    if not documents:
        return ()
    q = Counter(query)
    docs = tuple(Counter(d) for d in documents)
    sizes = tuple(sum(d.values()) for d in docs)
    avg = sum(sizes)/len(sizes) or 1.0
    df = Counter(term for terms in docs for term in terms if term in q)
    idf = {term:log1p((len(docs)-freq+0.5)/(freq+0.5))
           for term,freq in df.items()}
    out = []
    for words,length in zip(docs,sizes):
        norm = _K1*(1.0-_B+_B*length/avg)
        score = 0.0
        for term,factor in q.items():
            tf = words.get(term,0)
            if tf:
                score += idf[term]*tf*(_K1+1.0)/(tf+norm)*min(factor,2)
        out.append(score)
    return tuple(out)


def rank(question, events):
    """Hybrid word/character BM25 + weighted reciprocal rank fusion.

    Source order is only a deterministic newest-first tie-break or
    zero-match fallback. Each positive rank votes; a document with no
    lexical overlap does not receive fictitious RRF evidence. Return the
    original events in preference order for subsequent tokenizer packing.
    """
    collection = tuple(events)
    query = _words(question)
    docs = tuple(_words(_text(event)) for event in collection)
    words = _bm25(query, docs)
    chars = _bm25(_chars(query), tuple(_chars(doc) for doc in docs))
    fused = [0.0]*len(collection)
    for channel,weight in ((words,0.6),(chars,0.4)):
        order = sorted((i for i in range(len(channel)) if channel[i] > 0),
                       key=lambda i:(-channel[i],-i))
        # Equal lexical scores get equal rank; source order is not a
        # second relevance channel when two raw excerpts are identical.
        previous, place = None, 0
        for pos,i in enumerate(order,1):
            if channel[i] != previous:
                previous, place = channel[i],pos
            fused[i] += weight/(_RRF_K+place)
    return tuple(collection[i] for i in sorted(range(len(collection)),key=lambda i:(-fused[i],-i)))


def _arm(arm):
    if type(arm) is not str or arm not in ARMS:
        raise ValueError("unknown evidence arm")
    return arm


def _ids(events):
    values = {}
    for event in events:
        _text(event)
        e = event.get("id")
        if type(e) is not str or not e or e in values:
            raise ValueError("expected distinct nonempty opaque event IDs")
        values[e] = event
    return values


def _ordered_ids(ids):
    if type(ids) not in (tuple,list):
        raise ValueError("expected an explicit list of opaque event IDs")
    values = tuple(ids)
    if any(type(e) is not str or not e for e in values) or len(set(values)) != len(values):
        raise ValueError("expected distinct nonempty opaque event IDs")
    return values


def candidates(case, arm, *, oracle_ids=None):
    """Get preferences before packing. Never dereference a gold-answer field.

    Context requests newest first. Retrieval and Structured use identical
    ranked raw records. Oracle must be passed evaluator-derived IDs, never
    a gold answer. Symbolic receives the entire chronological history and
    is a non-model baseline (not a budget-matched evidence arm).
    """
    arm = _arm(arm)
    if arm != "oracle" and oracle_ids is not None:
        raise ValueError("oracle excerpt IDs only belong to the oracle arm")
    if not isinstance(case, Mapping):
        raise ValueError("case must be a mapping")
    if arm == "none":
        return ()
    events = tuple(case["events"])
    if arm == "context":
        return tuple(reversed(events))
    if arm in ("retrieval","structured"):
        return rank(case["question"],events)
    if arm == "symbolic":
        return events
    known = _ids(events)
    requested = set(_ordered_ids(oracle_ids))
    if not requested.issubset(known):
        raise ValueError("oracle excerpt ID absent from this history")
    # Packing priority is newest first; render retained excerpts in the
    # chronology of the full history, never sorted by opaque ID spelling.
    return tuple(e for e in reversed(events) if e["id"] in requested)


def chronological(selected, events):
    """Reorder already-selected evidence by actual source order, not opaque ID."""
    source = _ids(events)
    chosen = _ids(selected)
    if (not chosen.keys() <= source.keys() or
            any(chosen[e] != source[e] for e in chosen)):
        raise ValueError("selected evidence is not an unchanged source subset")
    return tuple(row for e,row in source.items() if e in chosen)


def render(event, arm, *, ordinal=None):
    """Per-record rendering only. Caller appends shared prompt/opaque ID headers.

    C provides the historical kind and optional public 1-based position.
    It does not label the winning value/current status, infer a timestamp
    from an ID, or insert normalized value or hidden labels.
    """
    arm = _arm(arm)
    if arm == "none":
        raise ValueError("no-evidence arm has no excerpts to render")
    raw = _text(event)
    if arm != "structured":
        return raw
    kind = event.get("kind")
    if type(kind) is not str or _KIND.fullmatch(kind) is None:
        raise ValueError("structured event needs its public historical kind")
    if ordinal is not None and (type(ordinal) is not int or ordinal < 1):
        raise ValueError("public historical ordinal must be a positive integer")
    where = f"; позиция в журнале: {ordinal}" if ordinal is not None else ""
    return f"[тип события: {kind}{where}]\n{raw}"


def evidence_recall(packed_ids, required_ids):
    """Evaluator-side coverage, not model input or proof of answer absence.

    Empty Gold requirements have undefined recall: absence of a required
    excerpt must not be reported as perfect retrieval of a positive fact.
    """
    retained = set(_ordered_ids(packed_ids))
    required = _ordered_ids(required_ids)
    found = tuple(e for e in required if e in retained)
    missing = tuple(e for e in required if e not in retained)
    return {"required":len(required), "found":len(found), "missing_ids":list(missing),
            "complete":not missing if required else None,
            "recall":len(found)/len(required) if required else None}
