"""V30.2 exact inference for the full three-coordinate affine-permutation family.

This module reads observations, not the oracle. Two canonical probes establish
three offsets and three nonzero scales, not the source-coordinate assignment.
There are six compatible models. The labelled third probe resolves ambiguity.
A prior/ranker never enters candidate generation, certification or consensus.
"""
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import islice, permutations
from math import factorial

MOD = 17
PERMS = tuple(permutations((0, 1, 2)))
PROBES = ((0, 0, 0), (1, 1, 1), (1, 2, 3))
Vec = tuple[int, int, int]
Model = dict[str, Vec]


class EvidenceError(ValueError):
    """Malformed observations, distinct from incompatible valid-shaped ones."""


@dataclass(frozen=True, slots=True)
class Identification:
    status: str
    candidates: tuple[Model, ...] = ()
    model: Model | None = None
    observed: int = 0


def _vec(value):
    if (type(value) not in (tuple, list) or len(value) != 3 or
            any(type(x) is not int or not 0 <= x < MOD for x in value)):
        raise ValueError("expected three integer residues")
    return tuple(value)


def _normalized_model(model):
    if not isinstance(model, Mapping) or set(model) != {"perm", "a", "b"}:
        raise ValueError("invalid model fields")
    p, a, b = (_vec(model[k]) for k in ("perm", "a", "b"))
    if p not in PERMS or 0 in a:
        raise ValueError("invalid permutation or zero scale")
    return {"perm": p, "a": a, "b": b}


def validate_model(model):
    """Accept tuple triples and their JSON-list representations, not booleans."""
    try:
        _normalized_model(model)
    except (TypeError, ValueError, KeyError):
        return False
    return True


def predict(model, x):
    m = _normalized_model(model)
    x = _vec(x)
    return tuple((a*x[k] + b) % MOD for k, a, b in zip(m["perm"], m["a"], m["b"]))


def inverse(model, goal):
    m = _normalized_model(model)
    y = _vec(goal)
    x = [0, 0, 0]
    for k, a, b, v in zip(m["perm"], m["a"], m["b"], y):
        x[k] = (pow(a, -1, MOD) * (v-b)) % MOD
    return tuple(x)


def _row(pair):
    if type(pair) not in (tuple, list) or len(pair) != 2:
        raise EvidenceError("each observation must be an input-output pair")
    try:
        return _vec(pair[0]), _vec(pair[1])
    except ValueError as exc:
        raise EvidenceError("invalid input or output in observed pair") from exc


def _rows(observations):
    try:
        rows = tuple(_row(pair) for pair in islice(iter(observations), len(PROBES)+1))
    except TypeError as exc:
        raise EvidenceError("observations must be iterable") from exc
    if tuple(x for x, _ in rows) != PROBES[:len(rows)]:
        raise EvidenceError("unexpected fixed probe or extra observation")
    return rows


def _six(b, unit):
    a = tuple((v-t) % MOD for v, t in zip(unit, b))
    if 0 in a:  # no allowed model fits the two canonical outputs
        return ()
    return tuple({"perm": p, "a": a, "b": b} for p in PERMS)


def candidates_after_two(observations):
    """Return all six compatible models, or () for a contradiction.

    Exactly two canonical input-output observations are required. Malformed
    vectors/order/sampling are EvidenceError, not negative empirical results.
    """
    rows = _rows(observations)
    if len(rows) != 2:
        raise EvidenceError("exactly two fixed observations required")
    return _six(rows[0][1], rows[1][1])


def certify(observations):
    """Return an exact candidate certificate for the fixed 0..3-witness protocol.

    A valid one-witness history does not enumerate every remaining model:
    status is 'insufficient'. A two-witness certificate keeps every candidate
    and deliberately never issues a learned model. No declared or inferred
    function outside this family can be certified.
    """
    try:
        rows = _rows(observations)
    except EvidenceError:
        return Identification("invalid_observations")
    n = len(rows)
    if n < 2:
        return Identification("insufficient", observed=n)
    models = _six(rows[0][1], rows[1][1])
    if not models:
        return Identification("contradiction", observed=n)
    if n == 2:
        return Identification("ambiguous", models, observed=n)
    x, y = rows[2]
    models = tuple(m for m in models if predict(m, x) == y)
    if not models:
        return Identification("contradiction", observed=n)
    # With nonzero scales modulo a prime and three distinct probe components,
    # distinct permutations cannot produce the same labelled observation.
    if len(models) != 1:
        raise AssertionError("labelled probe does not separate full permutations")
    return Identification("identified", models, models[0].copy(), observed=n)


def answer_if_unanimous(candidates, goal):
    """Goal preimage at two witnesses; refuse rank-only or incomplete subsets.

    All six candidates must be valid, include every possible permutation exactly
    once and agree on the offsets/scales furnished by the first two observations.
    A unanimous result does not by itself identify or allow persisting a model.
    """
    y = _vec(goal)
    try:
        models = tuple(_normalized_model(m) for m in islice(iter(candidates), len(PERMS)+1))
    except (TypeError, ValueError, KeyError):
        return None
    if (len(models) != len(PERMS) or {m["perm"] for m in models} != set(PERMS)
            or len({(m["a"],m["b"]) for m in models}) != 1):
        return None
    answers = {inverse(m, y) for m in models}
    return next(iter(answers)) if len(answers) == 1 else None


def count_two_observations(first, second):
    """Count all compatible full-family models for ANY first two observations.

    Let z be the number of zero input differences. Exactly z output differences
    also must be zero; otherwise no model fits. The matching partitions have
    z! and (3-z)! possible assignments. Each matched zero difference leaves
    16 scale choices, each matched nonzero difference fixes the scale. The
    first observation then fixes the offset. Valid witnesses therefore always
    leave at least six models, even with adaptively chosen second input.
    """
    x0, y0 = _row(first)
    x1, y1 = _row(second)
    z = sum(a == b for a, b in zip(x0, x1))
    if z != sum(a == b for a, b in zip(y0, y1)):
        return 0
    return factorial(z) * factorial(3-z) * (16**z)
