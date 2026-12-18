"""V30.2 shadow priors over the complete set of two-witness hypotheses.

This code ranks but never filters, confirms, persists or queries. Candidate
membership is rechecked against the D1 witness-only learner. All probabilities
are heuristic, not learned calibration; eval scoring belongs to the evaluator.
"""
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import islice, product

from .identify import MOD, candidates_after_two, predict, validate_model

PRIOR_NAMES = ("F", "G", "H")
EXACT_WEIGHT = 9
SHIFTED_WEIGHT = 4
OTHER_WEIGHT = 1

Vec = tuple[int, int, int]
ModelKey = tuple[Vec, Vec, Vec]


def model_key(model) -> ModelKey:
    """Canonical representation and lexical tie key (perm, then a, then b)."""
    if not isinstance(model, Mapping) or set(model) != {"perm", "a", "b"}:
        raise ValueError("invalid affine model")
    try:
        key = tuple(tuple(model[field]) for field in ("perm", "a", "b"))
    except TypeError as exc:
        raise ValueError("invalid affine model") from exc
    if not validate_model(_model(key)):
        raise ValueError("invalid affine model")
    return key


def _model(key):
    return {"perm":key[0], "a":key[1], "b":key[2]}


def _compose(left: ModelKey, right: ModelKey) -> ModelKey:
    """Apply left, then right. Products are never zero modulo the prime."""
    p, a, b = left
    q, c, d = right
    return (tuple(p[k] for k in q),
            tuple(c[j] * a[k] % MOD for j,k in enumerate(q)),
            tuple((c[j] * b[k] + d[j]) % MOD for j,k in enumerate(q)))


def composition_keys(prior_models) -> tuple[ModelKey, ...]:
    """Deduplicate all 36 length-2/3 words by induced transformation, not labels."""
    if not isinstance(prior_models, Mapping) or set(prior_models) != set(PRIOR_NAMES):
        raise ValueError("expected exactly F, G, H prior models")
    keys = tuple(model_key(prior_models[name]) for name in PRIOR_NAMES)
    exact = {_compose(f,g) for f,g in product(keys,repeat=2)}
    exact.update(_compose(_compose(f,g),h) for f,g,h in product(keys,repeat=3))
    return tuple(sorted(exact))


def _shifted(exact, first):
    x, y = first
    shifted = set()
    for key in exact:
        y0 = predict(_model(key), x)
        delta = tuple((observed - expected) % MOD for observed,expected in zip(y,y0))
        shifted.add((key[0],key[1],tuple((b+d) % MOD for b,d in zip(key[2],delta))))
    return shifted


@dataclass(frozen=True, slots=True)
class RankedAlternative:
    key: ModelKey
    kind: str
    weight: int
    probability: float

    @property
    def model(self):
        return _model(self.key)


@dataclass(frozen=True, slots=True)
class RankedPreference:
    status: str
    alternatives: tuple[RankedAlternative, ...]
    weight_sum: int

    @property
    def preferred(self):
        return self.alternatives[0].model if self.alternatives else None


def rank(observations, candidates, prior_models=None) -> RankedPreference:
    """Order exactly the six witness-only candidates, with strictly positive mass.

    A smaller or different candidate list raises ValueError rather than
    permitting a falsely confident score. Observations must be exactly the
    two canonical preconfirmation rows. If no compatible models exist,
    an empty list yields abstain; it never becomes a singleton by ranking.
    """
    obs = tuple(islice(iter(observations), 3))
    if len(obs) != 2:
        raise ValueError("ranking requires exactly two witnesses")
    canonical = tuple(model_key(m) for m in candidates_after_two(obs))
    supplied = tuple(model_key(m) for m in islice(iter(candidates), 7))
    if len(canonical) != len(supplied) or set(canonical) != set(supplied):
        raise ValueError("ranking requires the complete witness-compatible hypothesis set")
    if not canonical:
        return RankedPreference("abstain", (), 0)
    if len(canonical) != 6:
        raise ValueError("unexpected two-witness hypothesis count")
    if prior_models is None:
        exact, shifted = set(), set()
    else:
        exact = set(composition_keys(prior_models))
        shifted = _shifted(exact, obs[0])

    ranked = []
    for key in canonical:
        if prior_models is None:
            weight, kind = OTHER_WEIGHT, "uniform"
        elif key in exact:
            weight, kind = EXACT_WEIGHT, "exact"
        elif key in shifted:
            weight, kind = SHIFTED_WEIGHT, "shifted"
        else:
            weight, kind = OTHER_WEIGHT, "other"
        ranked.append((key, kind, weight))
    ranked.sort(key=lambda t: (-t[2], t[0]))
    total = sum(weight for _, _, weight in ranked)
    return RankedPreference("preferred", tuple(
        RankedAlternative(key, kind, weight, weight / total) for key, kind, weight in ranked
    ), total)
