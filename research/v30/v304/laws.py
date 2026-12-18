"""V30.4 finite catalogue and active experiment design, without tool access.

For x=(a,b,c) in F3^3, k=(u*a+v*b+w*c) mod 3 and prediction i is
P0[(i+k) mod 3]: a LEFT rotation of the output order, not a renaming of
input coordinates. Every law in this prewritten catalogue remains a hypothesis.
Open/heterogeneous behavior is always possible for a new tool, even after the
linear catalogue reduces to a singleton.
"""
from dataclasses import dataclass, field
from itertools import permutations, product

Point = tuple[int, int, int]
Perm = tuple[int, int, int]
Observation = tuple[Point, Perm]
POINTS = tuple(product(range(3), repeat=3))
DIAGONAL = ((0,0,0),(1,1,1),(2,2,2))
PERMS = tuple(permutations(range(3)))


class LawError(ValueError):
    """Malformed inputs are distinct from inconsistent valid observations."""


def _triple(vec):
    if (type(vec) not in (tuple,list) or len(vec) != 3 or
            any(type(v) is not int or v not in (0,1,2) for v in vec)):
        raise LawError("expected three F3 coordinates")
    return tuple(vec)


def _perm(vec):
    result = _triple(vec)
    if result not in PERMS:
        raise LawError("expected a permutation of 0,1,2")
    return result


@dataclass(frozen=True, slots=True, order=True)
class Law:
    p0: Perm
    u: int
    v: int
    w: int

    def __post_init__(self):
        object.__setattr__(self,"p0",_perm(self.p0))
        _triple((self.u,self.v,self.w))

    @property
    def coefficients(self):
        return (self.u,self.v,self.w)


CATALOGUE = tuple(Law(p0,*weights) for p0 in PERMS for weights in POINTS)


@dataclass(frozen=True, slots=True)
class Analysis:
    status: str
    candidates: tuple[Law, ...]
    observations: tuple[Observation, ...]
    next_probe: Point | None
    open_possible: bool = field(default=True, init=False)

    @property
    def candidate_count(self):
        return len(self.candidates)


@dataclass(frozen=True, slots=True)
class Forecast:
    point: Point
    counts: tuple[tuple[Perm,int], ...]
    within_linear: Perm | None
    observed_permutations: tuple[Perm, ...]
    open_possible: bool = field(default=True, init=False)

    @property
    def linear_distribution(self):
        """Counts, not calibrated open-world probabilities (zeroes included)."""
        return dict(self.counts)

    @property
    def exact_fact(self):
        """Unanimous historical observation, NEVER a prediction for a new tool."""
        return self.observed_permutations[0] if len(self.observed_permutations)==1 else None


def _rows(observations):
    try:
        out = []
        for row in observations:
            if type(row) not in (tuple,list) or len(row) != 2:
                raise LawError("expected observation pair (point, permutation)")
            out.append((_triple(row[0]),_perm(row[1])))
        return tuple(out)
    except TypeError as exc:
        raise LawError("observations must be iterable pairs") from exc


def _candidates(candidates):
    try:
        laws = tuple(candidates)
    except TypeError as exc:
        raise LawError("candidates must be iterable laws") from exc
    if any(type(law) is not Law for law in laws) or len(laws) != len(set(laws)):
        raise LawError("expected distinct linear catalogue laws")
    return laws


def _prediction(law, point):
    a,b,c = point
    k = (law.u*a + law.v*b + law.w*c) % 3
    p = law.p0
    return (p[k],p[(k+1)%3],p[(k+2)%3])


def predict(law, point):
    """Conditional catalogue prediction, not empirical truth."""
    if type(law) is not Law:
        raise LawError("expected a linear catalogue law")
    return _prediction(law,_triple(point))


def _filter(rows,candidates):
    return tuple(law for law in candidates if all(_prediction(law,x)==y for x,y in rows))


def filter_candidates(observations, candidates=CATALOGUE):
    """Keep ALL compatible catalogue laws; conflicting repeat observations fit none."""
    return _filter(_rows(observations),_candidates(candidates))


def _distribution(candidates,point):
    counts = dict.fromkeys(PERMS,0)
    for law in candidates:
        counts[_prediction(law,point)] += 1
    return counts


def distribution(candidates, point):
    """Exact counts in each of the six output-permutation buckets."""
    return _distribution(_candidates(candidates),_triple(point))


def _next(candidates,seen):
    remaining = len(candidates)
    if remaining <= 1:
        return None
    # E[remaining] under uniform mass over catalogue hypotheses is
    # sum(bucket sizes squared)/remaining. The denominator is common.
    # An uninformative choice scores n^2; do not propose it. The finite
    # coordinate sequence is lexical, so strict improvement resolves ties.
    best, choice = remaining*remaining, None
    for point in POINTS:
        if point not in seen:
            score = sum(n*n for n in _distribution(candidates,point).values())
            if score < best:
                best, choice = score, point
    return choice


def next_probe(candidates, observations):
    """Choose lexicographically among min-square splits, never repeat a point."""
    return _next(_candidates(candidates),{x for x,_ in _rows(observations)})


def infer(observations):
    rows = _rows(observations)
    survivors = _filter(rows,CATALOGUE)
    status = ("contradiction" if not survivors else
              "identified_within_linear" if len(survivors)==1 else "ambiguous")
    return Analysis(status,survivors,rows,_next(survivors,{x for x,_ in rows}))


def forecast(analysis,point):
    """Report scoped catalogue predictions and separate observed history."""
    if type(analysis) is not Analysis:
        raise LawError("expected analysis")
    point = _triple(point)
    counts = _distribution(analysis.candidates,point)
    support = tuple(p for p,n in counts.items() if n)
    measured = tuple(sorted({p for x,p in analysis.observations if x==point}))
    return Forecast(point,tuple(counts.items()),support[0] if len(support)==1 else None,measured)
