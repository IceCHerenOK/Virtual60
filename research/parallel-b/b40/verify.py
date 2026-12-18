"""Independent, standard-library B4.0 reference and numerical acceptance.

This module imports no compact implementation and does not launch a main run.
It accepts four callable readers; their isolation is the caller's responsibility.
"""

from __future__ import annotations

from itertools import chain
from math import fsum, isfinite
from operator import mul


G, D, K, R, V = 1024, 64, 8, 4, 60
EXACT_VECTORS, ARBITRARY_VECTORS = 323, 48


class VerificationError(ValueError):
    """The supplied code or fixtures failed this finite numerical experiment."""


def _require(ok, message):
    if not ok:
        raise VerificationError(message)


def _size(items, n, name):
    try:
        actual = len(items)
    except TypeError as error:
        raise VerificationError(f"{name} must be a sized sequence") from error
    _require(not isinstance(items, (bytes, str, bytearray)) and actual == n,
             f"{name} length {actual}; expected {n}")


def _nums(items, size, name):
    _size(items, size, name)
    result = []
    for i, value in enumerate(items):
        _require(type(value) in (float, int), f"{name}[{i}] is not a real numeric value")
        try:
            x = float(value)
        except OverflowError as error:
            raise VerificationError(f"{name}[{i}] overflows binary64") from error
        _require(isfinite(x), f"{name}[{i}] is not finite")
        result.append(x)
    _require(len(result) == size, f"{name} changed length during iteration")
    return tuple(result)


def _matrix(items, rows, cols, name):
    _size(items, rows, name)
    result = tuple(_nums(row, cols, f"{name}[{i}]") for i, row in enumerate(items))
    _require(len(result) == rows, f"{name} changed length during iteration")
    return result


def _ids(items, count, upper, name):
    _size(items, count, name)
    result = tuple(items)
    _require(len(result) == count, f"{name} changed length during iteration")
    for i, n in enumerate(result):
        _require(type(n) is int and 0 <= n < upper, f"{name}[{i}] outside [0,{upper})")
    return result


def _invoke(compact, vector, name, vector_number):
    try:
        values = compact(vector)
    except Exception as error:
        raise VerificationError(f"{name} compact call failed on vector {vector_number}: {type(error).__name__}") from error
    return _nums(values, G, f"{name} compact output for vector {vector_number}")


def _dot(row, vector):
    return fsum(map(mul, row, vector))


def _basis_column(vector):
    indices = [i for i, v in enumerate(vector) if v != 0.0]
    if len(indices) == 1 and vector[indices[0]] == 1.0:
        return indices[0]
    return None


def _exact(reference_W, vectors, compact_b4, compact_rvq):
    columns = tuple(_basis_column(vector) for vector in vectors)
    supplied = [c for c in columns if c is not None]
    _require(len(supplied) == D and set(supplied) == set(range(D)), "Exact fixtures do not cover the 64 basis vectors once each")
    for i, (vector, column) in enumerate(zip(vectors, columns, strict=True)):
        got_b4 = _invoke(compact_b4, vector, "exact B4", i)
        got_rvq = _invoke(compact_rvq, vector, "exact RVQ", i)
        if column is None:
            dense = (_dot(row, vector) for row in reference_W)
        else:
            dense = (row[column] for row in reference_W)
        for g, expected in enumerate(dense):
            _require(isfinite(expected), f"exact dense overflow/nonfinite vector={i} output={g}")
            if got_b4[g] != expected:
                raise VerificationError(f"exact B4 mismatch vector={i} output={g}: expected {expected!r}, got {got_b4[g]!r}")
            if got_rvq[g] != expected:
                raise VerificationError(f"exact RVQ mismatch vector={i} output={g}: expected {expected!r}, got {got_rvq[g]!r}")
    return {"vectors": len(vectors), "basis_vectors_via_column_lookup": len(supplied),
            "outputs_per_vector": G, "comparisons_per_path": len(vectors)*G,
            "comparisons_both_paths": 2*len(vectors)*G, "exact_numeric_equality_all": True,
            "B4": {"max_abs_error": 0.0}, "RVQ": {"max_abs_error": 0.0}}


def _expanded_reference(d, u, a, primary, v, residual):
    """Build two actual dense reference matrices from independent definitions."""
    b4_rows = []
    rvq_rows = []
    abs_b4_corrections = []
    for g in range(G):
        template = d[primary[g]]
        coeff = a[g]
        components = tuple(tuple(coeff[r]*u_value for u_value in u[r]) for r in range(R))
        b4_rows.append(tuple(fsum(chain((dj,), terms)) for dj, terms in zip(template, zip(*components), strict=True)))
        rvq_rows.append(tuple(fsum((dj, vj)) for dj, vj in zip(template, v[residual[g]], strict=True)))
        # Only absolute individual A[r]*U[r,j] terms are retained for the bound.
        # Taking abs(sum_r terms) would hide cancellation and weaken this oracle.
        abs_b4_corrections.append(tuple(tuple(map(abs, row)) for row in components))
    return b4_rows, rvq_rows, abs_b4_corrections


def _limit(bound, scale, name, i, g):
    _require(isfinite(scale) and scale >= 0.0, f"nonfinite expanded contribution sum {name} vector={i} output={g}")
    threshold = bound(scale)
    _require(type(threshold) in (float, int) and isfinite(threshold) and threshold >= 0,
             f"invalid bound {name} vector={i} output={g}")
    _require(scale != 0.0 or threshold == 0.0, f"zero contributions must have zero bound {name} vector={i} output={g}")
    return float(threshold)


def _update(report, method, i, g, expected, actual, scale, bound):
    _require(isfinite(expected), f"nonfinite dense output {method} vector={i} output={g}")
    tolerance = _limit(bound, scale, method, i, g)
    error = abs(actual-expected)
    if not isfinite(error) or error > tolerance:
        raise VerificationError(f"arbitrary {method} bound exceeded vector={i} output={g}: expected {expected!r}, "
                                f"got {actual!r}, absolute error {error!r}, tolerance {tolerance!r}, "
                                f"sum of expanded absolute contributions {scale!r}")
    ratio = error/tolerance if tolerance else 0.0
    if error > report["max_abs_error"]:
        report["max_abs_error"] = error
        report["max_error_at"] = {"vector": i, "output": g}
    if ratio > report["max_ratio_to_bound"]:
        report["max_ratio_to_bound"] = ratio
        report["max_ratio_at"] = {"vector": i, "output": g}
    report["max_bound"] = max(report["max_bound"], tolerance)
    report["max_abs_contribution_sum"] = max(report["max_abs_contribution_sum"], scale)
    if tolerance == 0:
        report["zero_bound_outputs"] += 1


def _arbitrary(d, u, a, primary, v, residual, vectors, bound, compact_b4, compact_rvq):
    for i in range(0, len(vectors), 2):
        _require(all(x == -y for x,y in zip(vectors[i], vectors[i+1], strict=True)),
                 f"arbitrary fixtures are not adjacent x/-x pairs at vector {i}")
    b4_rows, rvq_rows, b4_abs = _expanded_reference(d,u,a,primary,v,residual)
    d_absolute = tuple(tuple(map(abs,row)) for row in d)
    v_absolute = tuple(tuple(map(abs,row)) for row in v)
    reports = {m: {"max_abs_error":0.0,"max_ratio_to_bound":0.0,"max_bound":0.0,
                   "max_abs_contribution_sum":0.0,"zero_bound_outputs":0,
                   "max_error_at":None,"max_ratio_at":None} for m in ("B4","RVQ")}
    previous = None
    for i, vector in enumerate(vectors):
        got = (_invoke(compact_b4,vector,"arbitrary B4",i), _invoke(compact_rvq,vector,"arbitrary RVQ",i))
        x_absolute = tuple(map(abs, vector))
        d_contrib = tuple(tuple(map(mul,row,x_absolute)) for row in d_absolute)
        v_contrib = tuple(tuple(map(mul,row,x_absolute)) for row in v_absolute)
        for g in range(G):
            template = d_contrib[primary[g]]
            # One fsum sees all 64 |D*x| and all 4*64 |A*U*x| individually.
            scale_b4 = fsum(chain(template, *(map(mul,row,x_absolute) for row in b4_abs[g])))
            # The RVQ reference receives its own two terms at every input index.
            scale_rvq = fsum(chain(template, v_contrib[residual[g]]))
            _update(reports["B4"],"B4",i,g,_dot(b4_rows[g],vector),got[0][g],scale_b4,bound)
            _update(reports["RVQ"],"RVQ",i,g,_dot(rvq_rows[g],vector),got[1][g],scale_rvq,bound)
        if i%2 == 0:
            previous = got
        else:
            for name, pos, neg in zip(("B4","RVQ"), previous, got, strict=True):
                for g, (p,n) in enumerate(zip(pos,neg,strict=True)):
                    _require(p == -n, f"arbitrary {name} x/-x mismatch vectors={i-1},{i} output={g}: {p!r}, {n!r}")
            previous = None
    return {"vectors":len(vectors),"outputs_per_vector":G,"comparisons_per_path":len(vectors)*G,
            "comparisons_both_paths":2*len(vectors)*G,"all_within_expanded_absolute_bound":True,
            "odd_input_pairs":len(vectors)//2,"odd_output_value_pairs_per_path":len(vectors)//2*G,
            "all_odd_pairs_exact_numeric":True,**reports}


def verify(exact_W, exact_vectors, arbitrary_D,U,A,k,V,t, arbit_vectors, bound,
           compact_exact_B4, compact_exact_VQ, compact_arbit_B4, compact_arbit_VQ):
    """Return JSON-ready evidence or raise the first precise shape/numerical failure.

    `bound` receives a nonnegative sum of absolute expanded terms for one output,
    before cancellation. RVQ (the argument name uses VQ) and B4 use independent
    arbitrary references. No approximation-to-original-weights claim is tested.
    """
    for name, fn in (("bound",bound),("compact_exact_B4",compact_exact_B4),("compact_exact_VQ",compact_exact_VQ),
                     ("compact_arbit_B4",compact_arbit_B4),("compact_arbit_VQ",compact_arbit_VQ)):
        _require(callable(fn), f"{name} must be callable")
    reference = _matrix(exact_W,G,D,"exact_W")
    exact_x = _matrix(exact_vectors,EXACT_VECTORS,D,"exact_vectors")
    d = _matrix(arbitrary_D,K,D,"arbitrary_D")
    u = _matrix(U,R,D,"U")
    a = _matrix(A,G,R,"A")
    primary = _ids(k,G,K,"k")
    v = _matrix(V,60,D,"V")
    residual = _ids(t,G,60,"t")
    arbitrary_x = _matrix(arbit_vectors,ARBITRARY_VECTORS,D,"arbit_vectors")
    try:
        ex = _exact(reference,exact_x,compact_exact_B4,compact_exact_VQ)
        ar = _arbitrary(d,u,a,primary,v,residual,arbitrary_x,bound,compact_arbit_B4,compact_arbit_VQ)
    except OverflowError as error:
        raise VerificationError("Binary64 reference or bound arithmetic overflowed") from error
    return {"status":"VERIFIED","shape":{"output_rows":G,"input_width":D,"base_prototypes":K,
                                         "shared_directions":R,"residual_prototypes":60},
            "reference":"Independent expanded FP64 matrices, math.fsum dense dot; exact basis by column lookup",
            "bound_input":"One FP64 fsum over the absolute expanded summands, before cancellation",
            "numeric_equality_treats_signed_zero_as_equal":True,"exact":ex,"arbitrary":ar}
