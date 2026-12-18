"""Offline exact scoring for V32.0 synthetic histories.

Only the grader receives gold. A code can be right by coincidence: exact
accuracy and the availability of its required source turns are measured
separately. Code-only outputs do not establish which evidence the model used.
"""
from collections import defaultdict
from collections.abc import Mapping
from math import floor
from random import Random
from statistics import mean

from .semantics import parse_code

WINDOWS = ("full", "limited")
ARMS = ("context", "retrieval", "structured", "oracle", "none", "symbolic")
TRIPLET_VARIANTS = ("left", "right", "both-proposed")
UNKNOWN = "UNKNOWN"
POSITIVE_KINDS = frozenset(("confirmed", "replaced"))
NEGATIVE_KINDS = frozenset(("revoked", "conflict", "unconfirmed", "none"))


def _id(x):
    return type(x) is str and bool(x)


def _ids(x, name, *, unique=False):
    if (type(x) not in (list, tuple) or not all(_id(i) for i in x)
            or (unique and len(set(x)) != len(x))):
        raise ValueError(f"{name} must be a sequence of evidence IDs")
    return frozenset(x)


def _gold(gold):
    if not isinstance(gold, Mapping) or not gold:
        raise ValueError("expected nonempty closed gold keyed by case ID")
    out = {}
    seen_triples = set()
    for case, g in gold.items():
        if not _id(case) or not isinstance(g, Mapping):
            raise ValueError("invalid closed-gold row")
        a, k, w, f, v = (g.get(key) for key in ("answer", "kind", "world", "family", "variant"))
        if (type(a) is not str or type(k) is not str or parse_code(a) != a
                or (a == UNKNOWN) != (k in NEGATIVE_KINDS)
                or k not in POSITIVE_KINDS | NEGATIVE_KINDS):
            raise ValueError(f"noncanonical or contradictory gold answer: {case}")
        if (not (_id(w) or type(w) is int) or not _id(f) or not _id(v)):
            raise ValueError(f"invalid world/family/variant: {case}")
        ids = _ids(g.get("required"), "gold required", unique=True)
        if (k == "none") != (not ids):
            raise ValueError(f"missing sources or unjustified negative witness: {case}")
        if f == "T2":
            slot = (w, v)
            if v not in TRIPLET_VARIANTS or slot in seen_triples:
                raise ValueError(f"invalid or duplicate triplet variant: {case}")
            seen_triples.add(slot)
        out[case] = dict(answer=a, kind=k, world=w, family=f, variant=v, required=ids)
    return out


def _grade(row, gold):
    if not isinstance(row, Mapping):
        raise ValueError("expected public evaluation row")
    case, window, arm = (row.get(k) for k in ("case_id", "window", "arm"))
    if not _id(case) or case not in gold or window not in WINDOWS or arm not in ARMS:
        raise ValueError("unknown case, window, or arm")
    raw, tokens = row.get("raw"), row.get("prompt_tokens")
    if type(raw) is not str or type(tokens) is not int or tokens < 0:
        raise ValueError("raw must be text and prompt_tokens a nonnegative integer")
    visible = _ids(row.get("visible_ids"), "visible_ids")
    g = gold[case]
    predicted = parse_code(raw)
    exact = predicted == g["answer"]
    missing = g["required"] - visible
    sufficient = not missing
    concrete = predicted is not None and predicted != UNKNOWN
    unsupported_wrong = concrete and not exact
    unsupported_missing = concrete and not sufficient
    return dict(case_id=case, window=window, arm=arm, world=g["world"], family=g["family"],
                variant=g["variant"], kind=g["kind"], predicted=predicted,
                exact=exact, invalid=predicted is None, concrete=concrete, expected_unknown=g["answer"] == UNKNOWN,
                abstained=predicted == UNKNOWN, sufficient=sufficient, grounded=exact and sufficient,
                unsupported_concrete=unsupported_wrong or unsupported_missing,
                unsupported_wrong=unsupported_wrong, unsupported_missing=unsupported_missing,
                required_n=len(g["required"]), missing_n=len(missing), prompt_tokens=tokens)


def _rate(n, total):
    return n / total if total else None


def _arm(rows):
    n = len(rows)
    ex = sum(x["exact"] for x in rows)
    grounded = sum(x["grounded"] for x in rows)
    unk = sum(x["expected_unknown"] for x in rows)
    unk_ok = sum(x["expected_unknown"] and x["exact"] for x in rows)
    valid = sum(not x["invalid"] for x in rows)
    concrete = sum(x["concrete"] for x in rows)
    suf = sum(x["sufficient"] for x in rows)
    nonvacuous = sum(x["required_n"] != 0 for x in rows)
    nonvacuous_sufficient = sum(x["sufficient"] and x["required_n"] != 0 for x in rows)
    origins = sum(x["required_n"] for x in rows)
    missing_origins = sum(x["missing_n"] for x in rows)
    unsupported = sum(x["unsupported_concrete"] for x in rows)
    tokens = [x["prompt_tokens"] for x in rows]
    return dict(
        n=n, correct=ex, accuracy=_rate(ex, n),
        grounded_correct=grounded, grounded_accuracy=_rate(grounded, n),
        known_n=n-unk, known_correct=ex-unk_ok, known_accuracy=_rate(ex-unk_ok,n-unk),
        unknown_n=unk, unknown_correct=unk_ok, unknown_accuracy=_rate(unk_ok, unk),
        unknown_on_known=sum(x["abstained"] and not x["expected_unknown"] for x in rows),
        invalid=n-valid, invalid_rate=_rate(n-valid, n), concrete=concrete,
        unsupported_concrete=unsupported, unsupported_concrete_rate=_rate(unsupported, n),
        unsupported_given_concrete=_rate(unsupported, concrete),
        unsupported_wrong_concrete=sum(x["unsupported_wrong"] for x in rows),
        unsupported_missing_evidence=sum(x["unsupported_missing"] for x in rows),
        unsupported_wrong_and_missing=sum(x["unsupported_wrong"] and x["unsupported_missing"] for x in rows),
        sufficient=suf, evidence_recall=_rate(suf, n),
        evidence_required_n=nonvacuous, evidence_required_sufficient=nonvacuous_sufficient,
        nonvacuous_evidence_recall=_rate(nonvacuous_sufficient, nonvacuous),
        origin_ids_required=origins, origin_ids_visible=origins-missing_origins,
        origin_id_recall=_rate(origins-missing_origins, origins),
        accuracy_given_sufficient=_rate(grounded, suf),
        accuracy_given_insufficient=_rate(ex-grounded, n-suf),
        prompt_tokens_total=sum(tokens), prompt_tokens_mean=_rate(sum(tokens), n),
        prompt_tokens_max=max(tokens, default=0),
    )


def _triplet_gold(gold):
    by_world = defaultdict(dict)
    for case, g in gold.items():
        if g["family"] == "T2":
            by_world[g["world"]][g["variant"]] = case
    complete = []
    for slots in by_world.values():
        if set(slots) != set(TRIPLET_VARIANTS):
            continue
        ordered = tuple(slots[v] for v in TRIPLET_VARIANTS)
        answers = tuple(gold[c]["answer"] for c in ordered)
        if len(set(answers)) != 3 or answers[2] != UNKNOWN:
            raise ValueError("T2 requires two distinct confirmed codes and UNKNOWN")
        complete.append(ordered)
    return complete, len(by_world) - len(complete)


def _triplets(lookup, groups, incomplete_gold):
    complete = correct = grounded = 0
    for g in groups:
        if not all(c in lookup for c in g):
            continue
        complete += 1
        correct += all(lookup[c]["exact"] for c in g)
        grounded += all(lookup[c]["grounded"] for c in g)
    return dict(expected=len(groups), complete=complete, incomplete_gold=incomplete_gold,
                exact=correct, grounded=grounded, accuracy=_rate(correct, len(groups)),
                grounded_accuracy=_rate(grounded, len(groups)),
                accuracy_given_complete=_rate(correct, complete))


def _quantile(sorted_sample, p):
    z = p * (len(sorted_sample)-1)
    i = floor(z)
    return sorted_sample[i] + (z-i)*(sorted_sample[min(i+1, len(sorted_sample)-1)]-sorted_sample[i])


def _cluster_order(w):
    return (type(w).__name__, w)


def _pair(arms, gold, n_boot, seed):
    # No post-hoc pairwise deletion of difficult cases or malformed model
    # responses. Partial results remain descriptive and cannot yield a CI.
    a, c = arms["context"], arms["structured"]
    meta = dict(compared=("structured", "context"), expected_cases=len(gold),
                cases_both=len(set(a)&set(c)), missing_context=len(gold)-len(a),
                missing_structured=len(gold)-len(c), bootstrap_draws=n_boot, bootstrap_seed=seed)
    if set(a) != set(gold) or set(c) != set(gold):
        return dict(meta, status="incomplete", accuracy_delta=None, ci95=None, world_deltas=[])
    groups = defaultdict(list)
    for case in sorted(gold):
        groups[gold[case]["world"]].append(case)
    detail, ds = [], []
    for world in sorted(groups, key=_cluster_order):
        cases = groups[world]
        differences = [int(c[i]["exact"])-int(a[i]["exact"]) for i in cases]
        d = mean(differences)
        detail.append(dict(world=world, n=len(cases), accuracy_delta=d))
        ds.append(d)
    case_delta = (sum(x["exact"] for x in c.values())-sum(x["exact"] for x in a.values()))/len(gold)
    grounded_delta = (sum(x["grounded"] for x in c.values())-sum(x["grounded"] for x in a.values()))/len(gold)
    unsupported_delta = (sum(x["unsupported_concrete"] for x in c.values())-
                         sum(x["unsupported_concrete"] for x in a.values()))/len(gold)
    rng = Random(seed)
    n = len(ds)
    ci = None
    if n > 1:
        sample = sorted(mean(rng.choices(ds, k=n)) for _ in range(n_boot))
        ci = [_quantile(sample,.025), _quantile(sample,.975)]
    return dict(meta, status="ok" if ci is not None else "too_few_worlds",
                accuracy_delta=case_delta, grounded_accuracy_delta=grounded_delta,
                unsupported_concrete_rate_delta=unsupported_delta,
                world_macro_accuracy_delta=mean(ds), ci95=ci, n_worlds=n, world_deltas=detail)


def evaluate(rows, gold, *, n_boot=5000, seed=32000):
    """Score only host-supplied public row logs against a separate private gold map.

    Extra row keys are ignored; they cannot provide expected answers, observed
    IDs or trust just by name. Required IDs are scored against visible_ids,
    which must be logged by the host from the actual presented input, not a
    model-written claim or a retriever's unreleased internal state.
    """
    if type(n_boot) is not int or not 1 <= n_boot <= 100_000 or type(seed) is not int:
        raise ValueError("invalid bootstrap specification")
    truth = _gold(gold)
    tg, incomplete_gold = _triplet_gold(truth)
    by_window = {w:{a:{} for a in ARMS} for w in WINDOWS}
    graded = []
    for row in rows:
        x = _grade(row, truth)
        index = by_window[x["window"]][x["arm"]]
        cid = x["case_id"]
        if cid in index:
            raise ValueError("duplicate arm/window/case result")
        index[cid] = x
        graded.append(x)
    windows = {}
    for w in WINDOWS:
        arms = {}
        for arm, lookup in by_window[w].items():
            subset = list(lookup.values())
            by_kind = {k:_arm([x for x in subset if x["kind"] == k])
                       for k in sorted({x["kind"] for x in subset})}
            by_family = {f:_arm([x for x in subset if x["family"] == f])
                         for f in sorted({x["family"] for x in subset})}
            arms[arm] = dict(_arm(subset), expected=len(truth), missing=len(truth)-len(subset),
                             triplets=_triplets(lookup, tg, incomplete_gold), by_kind=by_kind, by_family=by_family)
        windows[w] = dict(arms=arms, paired_C_vs_A=_pair(by_window[w], truth, n_boot, seed))
    combined = {arm:dict(_arm([x for x in graded if x["arm"] == arm]), expected=2*len(truth),
                         missing=2*len(truth)-sum(x["arm"] == arm for x in graded)) for arm in ARMS}
    return dict(schema="virtual60.v32.score/1", n_gold_cases=len(truth),
                n_gold_worlds=len({g["world"] for g in truth.values()}), by_window=windows,
                combined=combined, rows=graded)

