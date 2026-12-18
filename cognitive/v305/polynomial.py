"""V30.5 exact bounded interpolation in the reduced POLY4 family over F3^3.

Hypothesis space: functions spanned by x^a*y^b*z^c with each exponent 0..2
and total degree at most four. The output is conditional on that family.
Unspanned test rows are never answered with a guessed completion.
"""
from dataclasses import dataclass
from functools import lru_cache
from itertools import product

Point = tuple[int, int, int]
Observation = tuple[Point, int]
F3 = (0,1,2)
POINTS = tuple(product(F3, repeat=3))
MONOMIALS = tuple(sorted((e for e in POINTS if sum(e)<=4),key=lambda e:(sum(e),e)))
WIDTH = len(MONOMIALS)
# Falling-factorial tensor basis on this lower set is triangular in the
# total-degree/lex ordering with diagonal product of the digit factorials.
# Its change of basis to reduced monomials is triangular and invertible.
FIXED_SCHEDULE = MONOMIALS


class PolynomialError(ValueError):
    """Malformed inputs, as distinguished from contradictory valid rows."""


def _scalar(v):
    if type(v) is not int or v not in F3:
        raise PolynomialError("expected an F3 scalar")
    return v


def _point(x):
    if type(x) not in (tuple,list) or len(x) != 3:
        raise PolynomialError("expected three F3 coordinates")
    return tuple(_scalar(v) for v in x)


def _coefficients(coeff):
    if type(coeff) not in (tuple,list) or len(coeff) != WIDTH:
        raise PolynomialError("expected 23 reduced polynomial coefficients")
    return tuple(_scalar(v) for v in coeff)


def _rows(observations):
    try:
        rows = []
        for pair in observations:
            if type(pair) not in (tuple,list) or len(pair) != 2:
                raise PolynomialError("expected observation pair (point, scalar)")
            rows.append((_point(pair[0]),_scalar(pair[1])))
        return tuple(rows)
    except TypeError as exc:
        raise PolynomialError("observations must be iterable pairs") from exc


def _feature(x):
    return tuple(pow(x[0], e[0], 3)*pow(x[1], e[1], 3)*pow(x[2], e[2], 3)%3
                 for e in MONOMIALS)


_FEATURES = {p:_feature(p) for p in POINTS}


def feature_row(point):
    """Immutable observation row in MONOMIALS order."""
    return _FEATURES[_point(point)]


def evaluate(coefficients, point):
    """Evaluate one explicit reduced coefficient vector (not an inferred fact)."""
    return sum(a*b for a,b in zip(_coefficients(coefficients),feature_row(point))) % 3


def fixed_schedule(limit=WIDTH):
    """Return a deterministic prefix of a rank-23 nonadaptive design."""
    if type(limit) is not int or not 0 <= limit <= WIDTH:
        raise PolynomialError("schedule prefix limit outside 0..23")
    return FIXED_SCHEDULE[:limit]


@dataclass(frozen=True, slots=True)
class ReducedRow:
    pivot: int
    coefficients: tuple[int,...]
    outcome: int
    weights: tuple[tuple[int,int],...]  # zero-based sparse F3 linear combination of observed rows


@dataclass(frozen=True, slots=True)
class Inconsistency:
    weights: tuple[tuple[int,int],...]  # 2 is -1 in F3
    syndrome: int = 1  # normalized so this weighted aggregate is exactly 0=1


@dataclass(frozen=True, slots=True)
class PolynomialAnalysis:
    status: str
    rank: int
    matrix: tuple[ReducedRow,...]
    observations: tuple[Observation,...]
    coefficients: tuple[int,...] | None
    witness: Inconsistency | None

    @property
    def augmented_rank(self):
        return self.rank + (self.witness is not None)


def _subtract(lhs,rhs,k):
    return tuple((a-k*b)%3 for a,b in zip(lhs,rhs))


def _weights_subtract(lhs,rhs,k):
    out = dict(lhs)
    for i,b in rhs:
        v = (out.get(i,0)-k*b)%3
        if v:
            out[i]=v
        else:
            out.pop(i,None)
    return tuple(sorted(out.items()))


def _scale(entries,k):
    return tuple((i,k*v%3) for i,v in entries)


def _reduce(observations):
    """Gauss-Jordan over F3 with signed provenance for the augmented column."""
    matrix = {}
    witness = None
    for i,(point,y) in enumerate(observations):
        vector = _FEATURES[point]
        weights = ((i,1),)
        for pivot,row in matrix.items():
            mult = vector[pivot]
            if mult:
                vector = _subtract(vector,row.coefficients,mult)
                y = (y-mult*row.outcome)%3
                weights = _weights_subtract(weights,row.weights,mult)
        pivot = next((j for j,v in enumerate(vector) if v),None)
        if pivot is None:
            if y and witness is None:
                # The only nonzero residues 1 and 2 are their own inverses.
                witness = Inconsistency(_scale(weights,y))
            continue
        lead = vector[pivot]
        if lead != 1:
            vector = tuple(v*lead%3 for v in vector)
            y = y*lead%3
            weights = _scale(weights,lead)
        for j,row in matrix.items():
            mult = row.coefficients[pivot]
            if mult:
                matrix[j] = ReducedRow(j,_subtract(row.coefficients,vector,mult),
                                       (row.outcome-mult*y)%3,
                                       _weights_subtract(row.weights,weights,mult))
        matrix[pivot]=ReducedRow(pivot,vector,y,weights)
    return tuple(matrix[j] for j in sorted(matrix)),witness


def infer(observations):
    """Fit the entire compatible affine space; only rank 23 yields coefficients."""
    rows = _rows(observations)
    matrix,witness = _reduce(rows)
    n = len(matrix)
    if witness is not None:
        return PolynomialAnalysis("contradiction",n,matrix,rows,None,witness)
    if n < WIDTH:
        return PolynomialAnalysis("underdetermined",n,matrix,rows,None,None)
    return PolynomialAnalysis("identified_within_poly4",n,matrix,rows,
                              tuple(row.outcome for row in matrix),None)


def predict(analysis, point):
    """Unique prediction within POLY4 if target evaluation is in observed span.

    A row outside the span can realize every F3 value over compatible maps;
    choosing the all-zero free-variable completion is not an exact inference.
    """
    if type(analysis) is not PolynomialAnalysis:
        raise PolynomialError("expected analysis")
    vector = feature_row(point)
    if analysis.witness is not None:
        return None
    y = 0
    for row in analysis.matrix:
        mult = vector[row.pivot]
        if mult:
            vector = _subtract(vector,row.coefficients,mult)
            y = (y+mult*row.outcome)%3
    return None if any(vector) else y


def possible_values(analysis, point):
    """All possible scalar outcomes inside POLY4, not a probability on laws."""
    answer = predict(analysis,point)
    return () if analysis.witness is not None else F3 if answer is None else (answer,)


@lru_cache(maxsize=1)
def _fixed_inverse():
    rows,witness = _reduce(tuple((x,0) for x in FIXED_SCHEDULE))
    if len(rows) != WIDTH or witness is not None:
        raise AssertionError("unisolvent fixed interpolation schedule failed")
    return tuple(row.weights for row in rows)


def interpolate(values):
    """Exact coefficients from full-width ground truths in FIXED_SCHEDULE order."""
    if type(values) not in (tuple,list) or len(values) != WIDTH:
        raise PolynomialError("expected target values for all 23 schedule points")
    y = tuple(_scalar(v) for v in values)
    return tuple(sum(y[i]*m for i,m in weights)%3 for weights in _fixed_inverse())
