"""V30.5 public finite-domain query policies, without oracle or outcome IO.

Each semantic candidate is its tuple of 27 residues in lexicographic point
order (000,...,222). Equivalent syntactic ASTs count once. Counts describe
hypotheses within a model class; none is a certificate about another tool.
"""
from __future__ import annotations

from itertools import product
from random import Random

POINTS = tuple(product(range(3), repeat=3))
INDEX = {p: i for i, p in enumerate(POINTS)}
CHECKPOINTS = (3, 5, 7, 9)
MAX_FIXED = 23


def _index(point):
    if (type(point) not in (tuple, list) or len(point) != 3 or
            not all(type(v) is int and 0 <= v < 3 for v in point)):
        raise ValueError("point must be a triple of residues")
    return INDEX[tuple(point)]


def _models(candidates):
    result = set()
    for signature in candidates:
        if (type(signature) not in (tuple, list) or len(signature) != len(POINTS) or
                not all(type(v) is int and 0 <= v < 3 for v in signature)):
            raise ValueError("candidate must be a full 27-point residue signature")
        result.add(tuple(signature))
    return tuple(sorted(result))


def _observations(rows):
    observed = {}
    conflict = False
    for point, value in rows:
        index = _index(point)
        if type(value) is not int or not 0 <= value < 3:
            raise ValueError("observed result must be a residue")
        if index in observed and observed[index] != value:
            conflict = True
        observed[index] = value
    return observed, conflict


def _pool_indices(pool):
    indices = tuple(_index(point) for point in pool)
    if len(set(indices)) != len(indices):
        raise ValueError("acquisition pool must not contain duplicate points")
    return tuple(sorted(indices))


def _available(seen, pool):
    used = {_index(point) for point in seen}
    return tuple(i for i in _pool_indices(pool) if i not in used)


def _limit(limit):
    if type(limit) is not int or not 0 <= limit <= MAX_FIXED:
        raise ValueError("schedule limit must be an integer in [0,23]")
    return limit


def _count_at(models, index):
    bins = [0, 0, 0]
    for signature in models:
        bins[signature[index]] += 1
    return tuple(bins)


def filter_candidates(candidates, observations):
    """Deduplicate then retain every function compatible with all observations."""
    models = _models(candidates)
    observed, conflict = _observations(observations)
    if conflict:
        return ()
    return tuple(sig for sig in models if all(sig[i] == y for i, y in observed.items()))


def distribution(candidates, point):
    """Finite-class counts by residue (0,1,2), not open-world probabilities."""
    return _count_at(_models(candidates), _index(point))


def active_probe(candidates, observations, *, pool=POINTS):
    """Select the minimum sum of squared category counts, with lexical ties.

    Candidates may be prefiltered; refiltering from the observations is
    idempotent. Return None only after the acquisition pool is used. Even
    within-class uniqueness or a contradiction does not cancel the equal-budget
    measurement: score ties then select the first still-permitted point.
    """
    observed, conflict = _observations(observations)
    models = _models(candidates)
    models = () if conflict else tuple(
        sig for sig in models if all(sig[i] == y for i, y in observed.items())
    )
    remaining = [i for i in _pool_indices(pool) if i not in observed]
    if not remaining:
        return None
    best = min(remaining, key=lambda i: sum(n*n for n in _count_at(models, i)))
    return POINTS[best]


def _split(group, index):
    bins = [[], [], []]
    for model in group:
        bins[model[index]].append(model)
    return tuple(bucket for bucket in bins if len(bucket) > 1)


def fixed_probes(catalogue, seen=(), limit=MAX_FIXED, *, pool=POINTS):
    """Greedy joint precomputation on the full catalogue, no outcomes.

    Minimize sum of squared prefix-partition sizes if each remaining point
    is appended. Ignoring groups already singleton only removes a constant
    from this ranking. The schedule continues lexically after separation.
    Seen excludes points only; it does not supply or condition on outcomes.
    """
    count = _limit(limit)
    models = _models(catalogue)
    remaining = list(_available(seen, pool))
    groups = (models,) if len(models) > 1 else ()
    selected = []
    while remaining and len(selected) < count:
        best = min(remaining, key=lambda i: sum(
            n*n for group in groups for n in _count_at(group, i)))
        selected.append(POINTS[best])
        remaining.remove(best)
        groups = tuple(bucket for group in groups for bucket in _split(group, best))
    return tuple(selected)


def random_probes(seed, seen=(), limit=MAX_FIXED, *, pool=POINTS):
    """Outcome-independent no-replacement schedule using a local RNG."""
    count = _limit(limit)
    if type(seed) is not int:
        raise ValueError("evaluator-supplied seed must be an integer")
    remaining = _available(seen, pool)
    # Draw a full schedule before taking any prefix so 3/5/7/9 are nested.
    return tuple(POINTS[i] for i in Random(seed).sample(remaining, len(remaining))[:count])


def linear_catalogue():
    """All 3^4 affine laws over F3, including constants, no candidate weighting."""
    return tuple(sorted({
        tuple((bias+u*x+v*y+w*z) % 3 for x, y, z in POINTS)
        for bias, u, v, w in product(range(3), repeat=4)
    }))


def lookup_distribution(observations, point):
    """Exact counts for all compatible arbitrary tables, without enumeration.

    The hypothesis class is all 3^27 functions F3^3 -> F3. Each unobserved
    point can take each value equally often; repeated contradictory answers
    reject all deterministic tables rather than inventing a preference.
    """
    i = _index(point)
    observed, conflict = _observations(observations)
    if conflict:
        return (0, 0, 0)
    unseen = len(POINTS) - len(observed)
    if i in observed:
        mass = 3**unseen
        return tuple(mass if y == observed[i] else 0 for y in range(3))
    return (3**(unseen-1),)*3
