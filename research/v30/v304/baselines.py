"""V30.4 baselines and an exact diagnostic independent of the hidden family.

All points are triples over F_3. No baseline reads the oracle implementation,
future observations, or the finite law catalog; the probe chooser receives
only its evaluator-supplied seed. Categorical weights are not certificates.
"""
from __future__ import annotations

from fractions import Fraction
from itertools import permutations, product
from random import Random

Point = tuple[int, int, int]
Perm = tuple[int, int, int]

POINTS = tuple(product(range(3), repeat=3))
DIAGONAL = ((0, 0, 0), (1, 1, 1), (2, 2, 2))
NON_DIAGONAL = tuple(point for point in POINTS if point not in DIAGONAL)
PERMS = tuple(permutations(range(3)))
FIXED = ((1, 0, 0), (0, 1, 0))


def _point(value) -> Point:
    if (type(value) not in (tuple, list) or len(value) != 3 or
            not all(type(v) is int and 0 <= v < 3 for v in value)):
        raise ValueError("point must contain three residues 0..2")
    return tuple(value)


def _perm(value) -> Perm:
    category = _point(value)
    if category not in PERMS:
        raise ValueError("category must be a permutation of 0,1,2")
    return category


def _rng(seed: int) -> Random:
    if type(seed) is not int:
        raise ValueError("evaluator-supplied seed must be an integer")
    return Random(seed)


def _quotient(point: Point) -> tuple[int, int]:
    x, y, z = point
    return (x-z) % 3, (y-z) % 3


def independent(point1: Point, point2: Point) -> bool:
    """Whether the two quotient vectors span F_3^3 / <(1,1,1)>.

    Subtracting coordinate 3 from coordinates 1/2 reduces the determinant
    with third column (1,1,1) to the displayed 2x2 determinant.
    """
    u, v = _quotient(_point(point1))
    s, t = _quotient(_point(point2))
    return (u*t-v*s) % 3 != 0


def random_probes(seed: int) -> tuple[Point, Point]:
    """Two uniform ordered draws without replacement among all 24 points."""
    first, second = _rng(seed).sample(NON_DIAGONAL, 2)
    return first, second


def redundant_probes(seed: int) -> tuple[Point, Point]:
    """Uniform first; uniform distinct second in the same projective direction."""
    rng = _rng(seed)
    first = rng.choice(NON_DIAGONAL)
    peers = tuple(p for p in NON_DIAGONAL if p != first and not independent(first, p))
    return first, rng.choice(peers)


def fixed_probes() -> tuple[Point, Point]:
    """A strong deterministic pair known to span the quotient, no outcomes read."""
    return FIXED


def memorized_distribution(observations, point: Point) -> dict[Perm, int]:
    """Local empirical counts, or equal prior weights for unseen points.

    With consistent repetitions this is one-hot at a seen point. For
    conflicting repetitions, only those local frequencies are returned;
    this baseline cannot infer a law and never produces an unconditional fact.
    """
    point = _point(point)
    counts: dict[Perm, int] = {}
    for observed_point, observed_category in observations:
        observed_point = _point(observed_point)
        category = _perm(observed_category)
        if observed_point == point:
            counts[category] = counts.get(category, 0) + 1
    return counts if counts else dict.fromkeys(PERMS, 1)


def random_rank2_probability() -> Fraction:
    """Exact (not sampled) probability of joint rank two for Random."""
    pairs = tuple(permutations(NON_DIAGONAL, 2))
    return Fraction(sum(independent(first, second) for first, second in pairs), len(pairs))
