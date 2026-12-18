"""V31-A bounded semantic filtering, with a counted synthetic query callback.

No fixture, persistence, true table or recipe is read here. Given a trusted
semantic catalog, filter by observed scalar replies only. A singleton is
conditional within that supplied class; an independent grader owns truth.
"""
from __future__ import annotations

from types import MappingProxyType

from ..v305 import ast, policies
from ..v305.polynomial import FIXED_SCHEDULE

POINTS = ast.POINTS
ACQUISITION_POINTS = tuple(sorted(FIXED_SCHEDULE))
ACQUISITION_INDICES = tuple(policies.INDEX[p] for p in ACQUISITION_POINTS)
AUDIT_ONLY_INDICES = tuple(i for i in range(len(POINTS)) if i not in ACQUISITION_INDICES)
MAX_SEMANTICS = 300_000


def _trit(x):
    return type(x) is int and 0 <= x < 3


def _signature(xs):
    if (type(xs) is not tuple or len(xs) != len(POINTS)
            or not all(_trit(x) for x in xs)):
        raise ValueError("expected an immutable 27-trit semantic signature")
    return xs


def combine(op, left, right):
    """Pointwise F3 operation on two signatures in canonical point order."""
    if type(op) is not str or op not in ("add","mul"):
        raise ValueError("expected the synthetic operation add or mul")
    a,b = _signature(left),_signature(right)
    if op == "add":
        return tuple((x+y)%3 for x,y in zip(a,b))
    return tuple((x*y)%3 for x,y in zip(a,b))


def _argmin_split(active, indices):
    """Identical V305 score after one-time validation/previous filtering."""
    chosen = None
    best = None
    for i in indices:
        bins = [0,0,0]
        for sig in active:
            bins[sig[i]] += 1
        score = bins[0]**2 + bins[1]**2 + bins[2]**2
        if best is None or score < best:
            chosen,best = i,score
    return chosen


def _solve(query, candidates, budget, *, frozen_leaf_policy):
    if not callable(query):
        raise ValueError("expected a counted point-query callback")
    if type(budget) is not int or not 0 <= budget <= len(ACQUISITION_INDICES):
        raise ValueError("probe budget outside the fixed acquisition pool")
    if type(candidates) not in (dict,MappingProxyType):
        raise ValueError("expected a semantic map")
    if len(candidates) > MAX_SEMANTICS:
        raise ValueError("in-memory semantic cap exceeded")
    active = tuple(sorted(_signature(s) for s in candidates))
    attempts = len(active)
    first_singleton = 0 if attempts == 1 else None
    score_evaluations = filter_checks = 0
    facts, observed = [], []
    unused = list(ACQUISITION_INDICES)
    for k in range(1,budget+1):
        score_evaluations += len(unused)*len(active)
        if frozen_leaf_policy:
            p = policies.active_probe(active,observed,pool=ACQUISITION_POINTS)
            idx = policies.INDEX[p]
        else:
            idx = _argmin_split(active,unused)
        # Query only points selected from the public pool using prior facts.
        # Invalid or failing replies are benchmark errors, not guessed trits.
        y = query(idx)
        if not _trit(y):
            raise ValueError("query must return one exact F3 trit")
        unused.remove(idx)
        facts.append([idx,y])
        observed.append((POINTS[idx],y))
        filter_checks += len(active)
        active = tuple(s for s in active if s[idx] == y)
        if len(active) == 1 and first_singleton is None:
            first_singleton = k
    remaining = len(active)
    table = active[0] if remaining == 1 else None
    return dict(
        table=table,
        payload=candidates[table] if remaining == 1 else None,
        facts=facts,
        attempts=attempts,
        remaining=remaining,
        status=("conditional" if remaining == 1 else
                "abstain" if remaining else "contradiction"),
        used_probes=len(facts),
        first_singleton=first_singleton,
        score_evaluations=score_evaluations,
        filter_checks=filter_checks,
    )


def learn_leaf(query, budget=9):
    """Synthesize one minimal V305 AST from actual observations, or abstain."""
    result = _solve(query,ast.catalog(),budget,frozen_leaf_policy=True)
    result["ast"] = result.pop("payload")
    return result


def solve(query, candidates, budget=9):
    """Filter a supplied semantic catalog with equal-budget active splitting.

    `attempts` is initial distinct semantic keys, not pair-generation count;
    `score_evaluations` counts candidate-point scores and excludes validation
    and sorting, and `filter_checks` counts single-reply eliminations. These
    metrics remain separate from the exact callback count `used_probes`.
    """
    return _solve(query,candidates,budget,frozen_leaf_policy=False)
