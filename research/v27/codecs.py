"""Virtual60 V27 self-contained tiled codec. NumPy only; no network, paths, or GPU.
Legacy functions below are selected from frozen project B3.5 source and manifest verified
at extraction time. Module namespaces are closures to avoid collisions between frozen
wire.py versions. V27 changes only outer tile layout, deterministic seed stream, and
adds an ordinary independent scalar control. No calibration or test activations in fit.
"""
import hashlib
import numbers
import struct
import time
from types import SimpleNamespace
import numpy as np


# Project legacy codec component; source provenance recorded separately.
def _make_b4_fit():
    import numpy as np

    def fit(E,W_energy):
        E=np.asarray(E,dtype=np.float64)
        if E.shape!=(1024,64) or not np.isfinite(E).all() or not (W_energy>0):
            raise ValueError('bad residual or denominator')
        _,s,vt=np.linalg.svd(E,full_matrices=False)
        U=vt[:4].copy()
        piv=np.argmax(np.abs(U),axis=1)
        U*=np.where(U[np.arange(4),piv]<0.,-1.,1.)[:,None]
        Uh=U.astype('<f2')
        Uf=Uh.astype(np.float64)
        gram=Uf @ Uf.T
        cond=float(np.linalg.cond(gram))
        if not np.isfinite(cond) or cond>1.e6 or np.linalg.matrix_rank(Uf)!=4:
            raise ValueError('rank or conditioning outside envelope')
        A=np.linalg.solve(gram,(E@Uf.T).T).T
        Ah=A.astype('<f2')
        if not np.isfinite(Ah).all():
            raise ValueError('nonfinite packed coefficients')
        after_U=E-A@Uf
        after_A=E-Ah.astype(np.float64)@Uf
        lower=float(s[4:]@s[4:]/W_energy)
        uerr=float(np.vdot(after_U,after_U)/W_energy)
        aerr=float(np.vdot(after_A,after_A)/W_energy)
        if uerr<lower-1.e-12 or aerr<uerr-1.e-12:
            raise AssertionError('rounded path beats its numerical lower bound')
        return Uh, Ah, {'lower':lower,'after_U':uerr,'after_A':aerr,
                        'U_quantization_loss':uerr-lower,'A_quantization_loss':aerr-uerr,
                        'gram_condition':cond,'singular_values_rank4':s[:4].tolist()}
    return SimpleNamespace(fit=fit)
b4_fit = _make_b4_fit()


# Project legacy codec component; source provenance recorded separately.
def _make_rvq_fit():
    from numbers import Integral

    from time import perf_counter

    import numpy as np

    ROWS, WIDTH, CENTERS, MAX_STEPS = 1024, 64, 60, 12

    _EPS = np.finfo(np.float64).eps

    def _row_squares(a):
        return np.einsum("ij,ij->i", a, a, optimize=False)

    def _distance_to_one(E, center):
        difference = E - center
        return _row_squares(difference)

    def _start(E, norms, seed):
        """Farthest-first (no seed), or kmeans++ with an independent PCG64."""
        rng = None if seed is None else np.random.Generator(np.random.PCG64(seed))
        first = int(np.argmax(norms)) if rng is None else int(rng.integers(len(E)))
        selected = np.empty(CENTERS, dtype=np.intp)
        used = np.zeros(len(E), dtype=bool)
        nearest = np.full(len(E), np.inf, dtype=np.float64)
        index = first
        for j in range(CENTERS):
            selected[j] = index
            used[index] = True
            np.minimum(nearest, _distance_to_one(E, E[index]), out=nearest)
            nearest[index] = 0.0
            if j + 1 == CENTERS:
                break
            if rng is None:
                # Exclude already chosen indices even when all distances are zero.
                index = int(np.argmax(np.where(used, -1.0, nearest)))
            else:
                cdf = np.cumsum(nearest, dtype=np.float64)
                total = cdf[-1]
                if total == 0.0:
                    index = int(np.flatnonzero(~used)[0])
                else:
                    draw = min(float(rng.random()) * total, np.nextafter(total, 0.0))
                    index = int(np.searchsorted(cdf, draw, side="right"))
                    if not 0 <= index < len(E) or used[index]:
                        raise ArithmeticError("invalid weighted center draw")
        return E[selected].copy()

    def _nearest(E, norms, centers):
        # Removing exact duplicate center vectors from distance calculations does
        # not alter the argmin: the surviving IDs are in first-appearance order.
        unique = np.sort(np.unique(centers, axis=0, return_index=True)[1])
        refs = centers[unique]
        ref_norms = _row_squares(refs)
        dist = np.einsum("ij,kj->ik", E, refs, optimize=False)
        dist *= -2.0
        dist += norms[:, None]
        dist += ref_norms[None, :]
        labels = np.argmin(dist, axis=1)
        if len(refs) > 1:
            # The fast norm identity can cancel around zero or near an equality.
            # Re-evaluate close candidates by direct FP64 squared differences and
            # keep labels ordered, so an exact tie goes to the first center.
            best = dist[np.arange(len(E)), labels]
            uncertainty = (256.0 * _EPS) * (norms + np.max(ref_norms))
            nearby = dist <= (best + uncertainty)[:, None]
            for row in np.flatnonzero(np.count_nonzero(nearby, axis=1) > 1):
                contenders = np.flatnonzero(nearby[row])
                diff = refs[contenders] - E[row]
                labels[row] = contenders[np.argmin(_row_squares(diff))]
        return unique[labels]

    def _sse(E, refs, assignment):
        delta = E - refs[assignment]
        value = float(np.sum(_row_squares(delta), dtype=np.float64))
        if not np.isfinite(value):
            raise ValueError("nonfinite FP64 residual SSE")
        return value

    def _one(E, norms, seed, name):
        start_time = perf_counter()
        centers = _start(E, norms, seed)
        labels = _nearest(E, norms, centers)
        converged = False
        for steps in range(1, MAX_STEPS + 1):
            mass = np.bincount(labels, minlength=CENTERS)
            sums = np.zeros((CENTERS, WIDTH), dtype=np.float64)
            np.add.at(sums, labels, E)
            nonempty = mass != 0
            centers[nonempty] = sums[nonempty] / mass[nonempty, None]
            # An empty center stays exactly where it was.
            new_labels = _nearest(E, norms, centers)
            if np.array_equal(new_labels, labels):
                converged = True
                break
            labels = new_labels

        before = _sse(E, centers, labels)
        packed_values = centers.astype("<f2")
        if not np.isfinite(packed_values).all():
            raise ValueError("nonfinite FP16 center after rounding")
        rounded = packed_values.astype(np.float64)
        fixed = _sse(E, rounded, labels)
        assigned = _nearest(E, norms, rounded)
        reassigned = _sse(E, rounded, assigned)
        report = {
            "name": name,
            "seed": seed,
            "seconds": float(perf_counter() - start_time),
            "iterations": steps,
            "converged": converged,
            "used_fp64": int(np.count_nonzero(np.bincount(labels, minlength=CENTERS))),
            "used_fp16": int(np.count_nonzero(np.bincount(assigned, minlength=CENTERS))),
            "pre_fp16_sse": before,
            "fp16_fixed_sse": fixed,
            "fp16_reassigned_sse": reassigned,
        }
        return packed_values, assigned.astype(np.uint8), report

    def fit(E, seed_pair):
        """Return V <f2[60,64], t uint8[1024], and Python-typed run diagnostics."""
        raw = np.asarray(E)
        if raw.shape != (ROWS, WIDTH) or raw.dtype.kind not in "fiu":
            raise ValueError("E must be one real numeric matrix of shape (1024,64)")
        E = np.ascontiguousarray(raw, dtype=np.float64)
        if not np.isfinite(E).all():
            raise ValueError("E is nonfinite")
        seeds = tuple(seed_pair)
        if len(seeds) != 2 or any(isinstance(i, (bool, np.bool_)) or not isinstance(i, Integral) or i < 0 for i in seeds):
            raise ValueError("expected exactly two nonnegative integer PCG64 seeds")

        winner = None
        reports = []
        try:
            # Preserve numeric failure as a failure, never silently keep Inf/NaN.
            with np.errstate(over="raise", invalid="raise"):
                norms = _row_squares(E)
                if not np.isfinite(norms).all():
                    raise ValueError("nonfinite FP64 residual norm")
                for i, (name, seed) in enumerate((
                    ("farthest_first", None),
                    ("kmeans_pp_1", int(seeds[0])),
                    ("kmeans_pp_2", int(seeds[1])),
                )):
                    V, t, report = _one(E, norms, seed, name)
                    reports.append(report)
                    score = report["fp16_reassigned_sse"]
                    if winner is None or score < winner[0]:
                        winner = (score, i, V, t)
        except FloatingPointError as exc:
            raise ValueError("RVQ fit exceeded the finite FP64 or FP16 range") from exc
        _, i, V, t = winner
        return V, t, {"selected_start": reports[i]["name"], "selected_index": i, "starts": reports}
    return SimpleNamespace(fit=fit)
rvq_fit = _make_rvq_fit()


# Project legacy codec component; source provenance recorded separately.
def _make_pack():
    import struct

    import sys

    import numpy as np

    ROWS = 1024

    WIDTH = 64

    BASE_ROWS = 8

    RANK = 4

    RESIDUAL_ROWS = 60

    SIZE = 10784

    _HEADER = struct.Struct("<4s6H16x")

    B4_HEADER = _HEADER.pack(b"B4D0", 1, ROWS, WIDTH, BASE_ROWS, RANK, 0)

    RVQ_HEADER = _HEADER.pack(b"RVQ0", 1, ROWS, WIDTH, BASE_ROWS, RESIDUAL_ROWS, 0)

    _HALF_LE = np.dtype("<f2")

    def _matrix(values, shape, name) -> bytes:
        if np.ma.isMaskedArray(values):
            raise TypeError(f"{name} must not be a masked array")
        data = np.asarray(values)
        if data.shape != shape:
            raise ValueError(f"{name} must have shape {shape}")
        if data.dtype.kind not in "iuf":
            raise TypeError(f"{name} must contain real numerical values")
        if not np.isfinite(data).all():
            raise ValueError(f"{name} contains nonfinite values")
        # Reject output overflow rather than serializing Inf; ordinary round-to-
        # nearest binary16 (including finite underflow) is part of the wire format.
        with np.errstate(over="ignore", invalid="ignore"):
            half = data.astype(_HALF_LE, order="C", copy=False)
        if not np.isfinite(half).all():
            raise ValueError(f"{name} rounds outside finite binary16")
        return half.tobytes(order="C")

    def _ids(values, limit: int, name: str) -> bytes:
        if np.ma.isMaskedArray(values):
            raise TypeError(f"{name} must not be a masked array")
        if isinstance(values, (bytes, bytearray)):
            data = np.frombuffer(values, dtype=np.uint8)
        else:
            data = np.asarray(values)
        if data.shape != (ROWS,):
            raise ValueError(f"{name} must have shape ({ROWS},)")
        if data.dtype.kind not in "iu":
            raise TypeError(f"{name} must contain integers, not coerced floats or booleans")
        if not isinstance(values, (np.ndarray, bytes, bytearray, memoryview)) and any(
                isinstance(item, (bool, np.bool_)) for item in values):
            raise TypeError(f"{name} must not contain boolean IDs")
        # Check before uint8 conversion: e.g. 256 must not wrap into a valid 0.
        if np.any(data < 0) or np.any(data >= limit):
            raise ValueError(f"{name} contains an out-of-range ID")
        return data.astype(np.uint8, copy=False).tobytes(order="C")

    def _finish(*parts) -> bytes:
        blob = b"".join(parts)
        if len(blob) != SIZE:
            raise RuntimeError("incorrect B4.1 output size")
        return blob

    def encode_b4(D, U, A, k) -> bytes:
        """Return B4D0: header, D (8x64), U (4x64), A (1024x4), k[1024]."""
        return _finish(B4_HEADER,
                       _matrix(D, (BASE_ROWS, WIDTH), "D"),
                       _matrix(U, (RANK, WIDTH), "U"),
                       _matrix(A, (ROWS, RANK), "A"),
                       _ids(k, BASE_ROWS, "k"))

    def encode_rvq(D, V, k, t) -> bytes:
        """Return RVQ0: header, D (8x64), V (60x64), k[1024], t[1024]."""
        return _finish(RVQ_HEADER,
                       _matrix(D, (BASE_ROWS, WIDTH), "D"),
                       _matrix(V, (RESIDUAL_ROWS, WIDTH), "V"),
                       _ids(k, BASE_ROWS, "k"),
                       _ids(t, RESIDUAL_ROWS, "t"))
    return SimpleNamespace(encode_b4=encode_b4, encode_rvq=encode_rvq)
pack = _make_pack()


# Project legacy codec component; source provenance recorded separately.
def _make_metrics():
    import math

    from random import Random

    from struct import Struct

    import numpy as np

    ROWS, WIDTH, BASES, DIRECTIONS, RESIDUAL_CODES = 1024, 64, 8, 4, 60

    FILE_BYTES, HEADER_BYTES = 10784, 32

    HEADER = Struct("<4s6H16x")

    class ScoreError(ValueError):
        """Invalid experiment data, wire format, or numerical agreement."""

    def _require(ok, message):
        if not ok:
            raise ScoreError(message)

    def _read_half(blob, start, end, rows, cols):
        _require(end - start == 2*rows*cols, "Reader binary16 span does not match registered shape")
        # Keep wire byte order explicit; promotion to native FP64 happens only after readback.
        a = np.frombuffer(blob, dtype="<f2", count=rows*cols, offset=start).reshape(rows, cols)
        _require(np.isfinite(a).all(), f"Nonfinite binary16 component at offset {start}")
        return a.astype(np.float64)

    def _read_ids(blob, start, limit):
        ids = np.frombuffer(blob, dtype=np.uint8, count=ROWS, offset=start)
        _require(ids.size == ROWS and int(ids.max()) < limit, f"Out-of-range wire index at offset {start}")
        return ids

    def _parse(blob, kind):
        _require(kind in ("b4", "rvq"), "Unknown B4.1 artifact kind (expected 'b4' or 'rvq')")
        _require(type(blob) is bytes and len(blob) == FILE_BYTES, "Expected one immutable 10,784-byte blob")
        magic = b"B4D0" if kind == "b4" else b"RVQ0"
        size = DIRECTIONS if kind == "b4" else RESIDUAL_CODES
        expect = HEADER.pack(magic, 1, ROWS, WIDTH, BASES, size, 0)
        _require(blob[:HEADER_BYTES] == expect, f"Wrong {kind} magic, version, shape, or reserved bytes")
        base = _read_half(blob, 32, 1056, BASES, WIDTH)
        if kind == "b4":
            dictionary = _read_half(blob, 1056, 1568, DIRECTIONS, WIDTH)
            coefficients = _read_half(blob, 1568, 9760, ROWS, DIRECTIONS)
            return base, dictionary, coefficients, _read_ids(blob, 9760, BASES), None
        dictionary = _read_half(blob, 1056, 8736, RESIDUAL_CODES, WIDTH)
        return base, dictionary, None, _read_ids(blob, 8736, BASES), _read_ids(blob, 9760, RESIDUAL_CODES)
    return SimpleNamespace(_parse=_parse)
metrics = _make_metrics()


# Project legacy codec component; source provenance recorded separately.
def _make_sign1():
    import struct

    import numpy as np

    ROWS = 1024

    WIDTH = 64

    BASE_ROWS = 8

    GROUP_ROWS = 4

    GROUP_COUNT = ROWS // GROUP_ROWS

    PACKED_WIDTH = WIDTH // 8

    SIZE = 10784

    HEADER = struct.Struct("<4s6H16x").pack(b"SGN1", 1, ROWS, WIDTH, BASE_ROWS, GROUP_ROWS, 0)

    _HALF_LE = np.dtype("<f2")

    def _matrix(values, shape, name):
        if np.ma.isMaskedArray(values):
            raise TypeError(f"{name} must not be a masked array")
        data = np.asarray(values)
        if data.shape != shape:
            raise ValueError(f"{name} must have shape {shape}")
        if data.dtype.kind not in "iuf":
            raise TypeError(f"{name} must contain real numerical values")
        with np.errstate(over="ignore", invalid="ignore"):
            wide = np.asarray(data, dtype=np.float64, order="C")
        if not np.isfinite(wide).all():
            raise ValueError(f"{name} contains values outside the finite FP64 range")
        return wide

    def _half_values(values, name):
        with np.errstate(over="ignore", invalid="ignore"):
            rounded = values.astype(_HALF_LE, order="C", copy=False)
        if not np.isfinite(rounded).all():
            raise ValueError(f"{name} rounds outside finite binary16")
        return rounded

    def _ids(values):
        if np.ma.isMaskedArray(values):
            raise TypeError("k must not be a masked array")
        if isinstance(values, (bytes, bytearray)):
            raw = np.frombuffer(values, dtype=np.uint8)
        else:
            raw = np.asarray(values)
        if raw.shape != (ROWS,):
            raise ValueError(f"k must have shape ({ROWS},)")
        if raw.dtype.kind not in "iu":
            raise TypeError("k must contain integer IDs")
        if not isinstance(values, (np.ndarray, bytes, bytearray, memoryview)) and any(
                isinstance(item, (bool, np.bool_)) for item in values):
            raise TypeError("k must not contain boolean IDs")
        if np.any(raw < 0) or np.any(raw >= BASE_ROWS):
            raise ValueError("k contains an out-of-range ID")
        return raw.astype(np.uint8, copy=False)

    def encode(D, E, k) -> bytes:
        """Serialize shared D/k and the group scales and sign bits derived from E."""
        base = _half_values(_matrix(D, (BASE_ROWS, WIDTH), "D"), "D")
        residue = _matrix(E, (ROWS, WIDTH), "E")
        ids = _ids(k)
        with np.errstate(over="ignore", invalid="ignore"):
            average = np.abs(residue).reshape(GROUP_COUNT, GROUP_ROWS * WIDTH).mean(
                axis=1, dtype=np.float64)
        scales = _half_values(average, "scales")
        packed = np.packbits(residue >= 0.0, axis=1, bitorder="little")
        if packed.shape != (ROWS, PACKED_WIDTH):
            raise RuntimeError("incorrect SIGN1 sign shape")
        blob = b"".join((HEADER, base.tobytes(order="C"), scales.tobytes(order="C"),
                         packed.tobytes(order="C"), ids.tobytes(order="C")))
        if len(blob) != SIZE:
            raise RuntimeError("incorrect SIGN1 package size")
        return blob
    return SimpleNamespace(encode=encode)
sign1 = _make_sign1()


# Project legacy codec component; source provenance recorded separately.
def _make_quality():
    import math

    from struct import Struct, pack_into

    import numpy as np

    ROWS, WIDTH, BASES, GROUP_ROWS = 1024, 64, 8, 4

    GROUPS = ROWS//GROUP_ROWS

    SIZE, BASE_AT, SCALE_AT, BITS_AT, K_AT = 10784, 32, 1056, 1568, 9760

    HEADER = Struct("<4s6H16x").pack(b"SGN1",1,ROWS,WIDTH,BASES,GROUP_ROWS,0)

    class WireError(ValueError):
        pass

    def _require(ok, message):
        if not ok:
            raise WireError(message)

    def _parts(blob):
        _require(type(blob) is bytes and len(blob)==SIZE, "Expected one immutable 10784-byte SGN1 container")
        _require(blob[:BASE_AT]==HEADER, "Wrong SGN1 magic, version, shape, or reserved bytes")
        d=np.frombuffer(blob,dtype="<f2",count=BASES*WIDTH,offset=BASE_AT).astype(np.float64).reshape(BASES,WIDTH)
        scales=np.frombuffer(blob,dtype="<f2",count=GROUPS,offset=SCALE_AT).astype(np.float64)
        packed=np.frombuffer(blob,dtype=np.uint8,count=ROWS*WIDTH//8,offset=BITS_AT).reshape(ROWS,WIDTH//8)
        codes=np.frombuffer(blob,dtype=np.uint8,count=ROWS,offset=K_AT)
        _require(np.isfinite(d).all() and np.isfinite(scales).all(), "Nonfinite SGN1 binary16 base or scale")
        _require(np.all(scales>=0),"Negative SGN1 group scale")  # Numerical signed zero is valid.
        _require(int(codes.max())<BASES,"Out-of-range SGN1 base ID")
        # Exact registered row-major wire bit order: low-order bit first, 1→+1, 0→−1.
        signs=np.unpackbits(packed,axis=1,bitorder="little").astype(np.int8)*2-1
        return d,scales,signs,codes

    def dense_decode(blob):
        """Independent materialized FP64 row representation, never used inside compact evaluate."""
        d,scales,signs,codes=_parts(blob)
        return d[codes]+np.repeat(scales,GROUP_ROWS)[:,None]*signs
    return SimpleNamespace(dense_decode=dense_decode)
quality = _make_quality()


# Project legacy codec component; source provenance recorded separately.
def _make_product():
    from numbers import Integral

    from time import perf_counter

    import numpy as np

    ROWS, WIDTH, HALF_WIDTH, CENTERS, MAX_STEPS = 1024, 64, 32, 52, 12

    _EPS = np.finfo(np.float64).eps

    def _row_squares(a):
        return np.einsum("ij,ij->i", a, a, optimize=False)

    def _distance_to_one(E, center):
        difference = E - center
        return _row_squares(difference)

    def _start(E, norms, seed):
        """Farthest-first (no seed), or kmeans++ with an independent PCG64."""
        rng = None if seed is None else np.random.Generator(np.random.PCG64(seed))
        first = int(np.argmax(norms)) if rng is None else int(rng.integers(len(E)))
        selected = np.empty(CENTERS, dtype=np.intp)
        used = np.zeros(len(E), dtype=bool)
        nearest = np.full(len(E), np.inf, dtype=np.float64)
        index = first
        for j in range(CENTERS):
            selected[j] = index
            used[index] = True
            np.minimum(nearest, _distance_to_one(E, E[index]), out=nearest)
            nearest[index] = 0.0
            if j + 1 == CENTERS:
                break
            if rng is None:
                # Exclude already chosen indices even when all distances are zero.
                index = int(np.argmax(np.where(used, -1.0, nearest)))
            else:
                cdf = np.cumsum(nearest, dtype=np.float64)
                total = cdf[-1]
                if total == 0.0:
                    index = int(np.flatnonzero(~used)[0])
                else:
                    draw = min(float(rng.random()) * total, np.nextafter(total, 0.0))
                    index = int(np.searchsorted(cdf, draw, side="right"))
                    if not 0 <= index < len(E) or used[index]:
                        raise ArithmeticError("invalid weighted center draw")
        return E[selected].copy()

    def _nearest(E, norms, centers):
        # Removing exact duplicate center vectors from distance calculations does
        # not alter the argmin: the surviving IDs are in first-appearance order.
        unique = np.sort(np.unique(centers, axis=0, return_index=True)[1])
        refs = centers[unique]
        ref_norms = _row_squares(refs)
        dist = np.einsum("ij,kj->ik", E, refs, optimize=False)
        dist *= -2.0
        dist += norms[:, None]
        dist += ref_norms[None, :]
        labels = np.argmin(dist, axis=1)
        if len(refs) > 1:
            # The fast norm identity can cancel around zero or near an equality.
            # Re-evaluate close candidates by direct FP64 squared differences and
            # keep labels ordered, so an exact tie goes to the first center.
            best = dist[np.arange(len(E)), labels]
            uncertainty = (256.0 * _EPS) * (norms + np.max(ref_norms))
            nearby = dist <= (best + uncertainty)[:, None]
            for row in np.flatnonzero(np.count_nonzero(nearby, axis=1) > 1):
                contenders = np.flatnonzero(nearby[row])
                diff = refs[contenders] - E[row]
                labels[row] = contenders[np.argmin(_row_squares(diff))]
        return unique[labels]

    def _sse(E, refs, assignment):
        delta = E - refs[assignment]
        value = float(np.sum(_row_squares(delta), dtype=np.float64))
        if not np.isfinite(value):
            raise ValueError("nonfinite FP64 residual SSE")
        return value

    def _one(E, norms, seed, name):
        start_time = perf_counter()
        centers = _start(E, norms, seed)
        labels = _nearest(E, norms, centers)
        converged = False
        for steps in range(1, MAX_STEPS + 1):
            mass = np.bincount(labels, minlength=CENTERS)
            sums = np.zeros((CENTERS, HALF_WIDTH), dtype=np.float64)
            np.add.at(sums, labels, E)
            nonempty = mass != 0
            centers[nonempty] = sums[nonempty] / mass[nonempty, None]
            # An empty center stays exactly where it was.
            new_labels = _nearest(E, norms, centers)
            if np.array_equal(new_labels, labels):
                converged = True
                break
            labels = new_labels

        before = _sse(E, centers, labels)
        packed_values = centers.astype("<f2")
        if not np.isfinite(packed_values).all():
            raise ValueError("nonfinite FP16 center after rounding")
        rounded = packed_values.astype(np.float64)
        fixed = _sse(E, rounded, labels)
        assigned = _nearest(E, norms, rounded)
        reassigned = _sse(E, rounded, assigned)
        report = {
            "name": name,
            "seed": seed,
            "seconds": float(perf_counter() - start_time),
            "iterations": steps,
            "converged": converged,
            "used_fp64": int(np.count_nonzero(np.bincount(labels, minlength=CENTERS))),
            "used_fp16": int(np.count_nonzero(np.bincount(assigned, minlength=CENTERS))),
            "pre_fp16_sse": before,
            "fp16_fixed_sse": fixed,
            "fp16_reassigned_sse": reassigned,
        }
        return packed_values, assigned.astype(np.uint8), report

    def _fit_half(half, pair):
        norms = _row_squares(half)
        if not np.isfinite(norms).all():
            raise ValueError("nonfinite FP64 residual norm")
        winner = None
        reports = []
        for i, (name, seed) in enumerate((
            ("farthest_first", None),
            ("kmeans_pp_1", pair[0]),
            ("kmeans_pp_2", pair[1]),
        )):
            V, t, report = _one(half, norms, seed, name)
            reports.append(report)
            score = report["fp16_reassigned_sse"]
            if winner is None or score < winner[0]:
                winner = (score, i, V, t)
        _, i, V, t = winner
        return V, t, {"selected_start": reports[i]["name"], "selected_index": i, "starts": reports}

    def fit(E, seeds):
        """Fit contiguous halves; return <f2[2,52,32], uint8[2,1024], and diagnostics."""
        raw = np.asarray(E)
        if raw.shape != (ROWS, WIDTH) or raw.dtype.kind not in "fiu":
            raise ValueError("E must be one real numeric matrix of shape (1024,64)")
        E = np.ascontiguousarray(raw, dtype=np.float64)
        if not np.isfinite(E).all():
            raise ValueError("E is nonfinite")

        seeds = tuple(seeds)
        if len(seeds) != 4 or any(
            isinstance(seed, (bool, np.bool_)) or not isinstance(seed, Integral)
            or not 0 <= int(seed) < (1 << 64)
            for seed in seeds
        ):
            raise ValueError("expected four uint64 PCG64 seeds")
        seeds = tuple(int(seed) for seed in seeds)
        if len(set(seeds)) != 4:
            raise ValueError("the four PCG64 seeds must be distinct")

        V = np.empty((2, CENTERS, HALF_WIDTH),dtype="<f2")
        t = np.empty((2, ROWS),dtype=np.uint8)
        halves = []
        try:
            # Keep each fixed half contiguous for the serial distance kernels.
            with np.errstate(over="raise", invalid="raise"):
                for i in range(2):
                    start = i * HALF_WIDTH
                    half = np.ascontiguousarray(E[:, start:start+HALF_WIDTH])
                    V[i], t[i], report = _fit_half(half, seeds[2*i:2*i+2])
                    halves.append(report)
        except FloatingPointError as exc:
            raise ValueError("Product VQ fit exceeded the finite FP64 or FP16 range") from exc

        selected = [h["starts"][h["selected_index"]] for h in halves]
        summary = {field: sum(r[field] for r in selected)
                   for field in ("pre_fp16_sse", "fp16_fixed_sse", "fp16_reassigned_sse")}
        summary.update(halves=halves, used_per_half=[r["used_fp16"] for r in selected],
                       seconds=sum(r["seconds"] for h in halves for r in h["starts"]))
        return V, t, summary
    return SimpleNamespace(fit=fit)
product = _make_product()


# Project legacy codec component; source provenance recorded separately.
def _make_pqwire():
    import struct

    import numpy as np

    ROWS = 1024

    WIDTH = 64

    BASE_ROWS = 8

    HALF_ROWS = 52

    HALVES = 2

    HALF_WIDTH = WIDTH // HALVES

    SIZE = 10784

    HEADER = struct.Struct("<4s6H16x").pack(b"PQV2", 1, ROWS, WIDTH, BASE_ROWS, HALF_ROWS, HALVES)

    _HALF_LE = np.dtype("<f2")

    def _book(values, shape, name) -> bytes:
        if np.ma.isMaskedArray(values):
            raise TypeError(f"{name} must not be a masked array")
        data = np.asarray(values)
        if data.shape != shape:
            raise ValueError(f"{name} must have shape {shape}")
        if data.dtype.kind not in "iuf":
            raise TypeError(f"{name} must contain real numerical values")
        if not np.isfinite(data).all():
            raise ValueError(f"{name} contains nonfinite values")
        with np.errstate(over="ignore", invalid="ignore"):
            half = data.astype(_HALF_LE, order="C", copy=False)
        if not np.isfinite(half).all():
            raise ValueError(f"{name} rounds outside finite binary16")
        return half.tobytes(order="C")

    def _codes(values, shape, limit, name) -> bytes:
        if np.ma.isMaskedArray(values):
            raise TypeError(f"{name} must not be a masked array")
        if isinstance(values, (bytes, bytearray)):
            raw = np.frombuffer(values, dtype=np.uint8)
        else:
            raw = np.asarray(values)
        if raw.shape != shape:
            raise ValueError(f"{name} must have shape {shape}")
        if raw.dtype.kind not in "iu":
            raise TypeError(f"{name} must contain integer IDs")
        if isinstance(values, (list, tuple)):
            groups = (values,) if len(shape) == 1 else values
            if any(isinstance(i, (bool, np.bool_)) for row in groups for i in row):
                raise TypeError(f"{name} must not contain boolean IDs")
        if np.any(raw < 0) or np.any(raw >= limit):
            raise ValueError(f"{name} contains an out-of-range ID")
        return raw.astype(np.uint8, copy=False).tobytes(order="C")

    def encode(D, V, k, t) -> bytes:
        """Return a single 10784-byte PQV2 record; t[half,row] is half-major."""
        base = _book(D, (BASE_ROWS, WIDTH), "D")
        residual = _book(V, (HALVES, HALF_ROWS, HALF_WIDTH), "V")
        half_ids = _codes(t, (HALVES, ROWS), HALF_ROWS, "t")
        base_ids = _codes(k, (ROWS,), BASE_ROWS, "k")
        blob = b"".join((HEADER, base, residual, half_ids, base_ids))
        if len(blob) != SIZE:
            raise RuntimeError("incorrect PQV2 record size")
        return blob
    return SimpleNamespace(encode=encode)
pqwire = _make_pqwire()


# Project legacy codec component; source provenance recorded separately.
def _make_quality_pq():
    import math

    from struct import Struct

    import numpy as np

    ROWS, WIDTH, HALF, BASES, CENTRES = 1024, 64, 32, 8, 52

    SIZE, D_AT, V_AT, T_AT, K_AT = 10784, 32, 1056, 7712, 9760

    HEADER = Struct("<4s6H16x").pack(b"PQV2",1,ROWS,WIDTH,BASES,CENTRES,2)

    class WireError(ValueError):
        pass

    def _wire(ok,msg):
        if not ok:
            raise WireError(msg)

    def _parse(blob):
        _wire(type(blob) is bytes and len(blob)==SIZE,"Expected one immutable 10784-byte PQV2 container")
        _wire(blob[:D_AT]==HEADER,"Wrong PQV2 magic, version, shape, or reserved bytes")
        d=np.frombuffer(blob,dtype="<f2",count=BASES*WIDTH,offset=D_AT).astype(np.float64).reshape(BASES,WIDTH)
        centres=np.frombuffer(blob,dtype="<f2",count=2*CENTRES*HALF,offset=V_AT).astype(np.float64).reshape(2,CENTRES,HALF)
        residual_ids=np.frombuffer(blob,dtype=np.uint8,count=2*ROWS,offset=T_AT).reshape(2,ROWS)
        k=np.frombuffer(blob,dtype=np.uint8,count=ROWS,offset=K_AT)
        _wire(np.isfinite(d).all() and np.isfinite(centres).all(),"Nonfinite PQV2 binary16 base or half centre")
        _wire(int(k.max())<BASES,"Out-of-range PQV2 base ID")
        _wire(int(residual_ids[0].max())<CENTRES and int(residual_ids[1].max())<CENTRES,
              "Out-of-range PQV2 half-centre ID")
        return d,centres,residual_ids,k

    def _decode(d,centres,t,k):
        rows=d[k]
        rows[:,:HALF]+=centres[0,t[0]]
        rows[:,HALF:]+=centres[1,t[1]]
        return rows

    def dense(blob):
        """Independent FP64 [1024,64] reconstruction for validation only."""
        return _decode(*_parse(blob))
    return SimpleNamespace(dense=dense)
quality_pq = _make_quality_pq()


# Project legacy codec component; source provenance recorded separately.
def _make_localvq():
    from numbers import Integral

    from time import perf_counter

    import numpy as np

    ROWS, WIDTH, HALF_WIDTH, RVQ_CENTERS, PQ_CENTERS, MAX_STEPS = 256, 64, 32, 15, 13, 12

    _EPS = np.finfo(np.float64).eps

    def _row_squares(a):
        return np.einsum("ij,ij->i", a, a, optimize=False)

    def _distance_to_one(E, center):
        difference = E - center
        return _row_squares(difference)

    def _start(E, norms, center_count, seed):
        """Farthest-first (no seed), or kmeans++ with an independent PCG64."""
        rng = None if seed is None else np.random.Generator(np.random.PCG64(seed))
        first = int(np.argmax(norms)) if rng is None else int(rng.integers(len(E)))
        selected = np.empty(center_count, dtype=np.intp)
        used = np.zeros(len(E), dtype=bool)
        nearest = np.full(len(E), np.inf, dtype=np.float64)
        index = first
        for j in range(center_count):
            selected[j] = index
            used[index] = True
            np.minimum(nearest, _distance_to_one(E, E[index]), out=nearest)
            nearest[index] = 0.0
            if j + 1 == center_count:
                break
            if rng is None:
                # Exclude already chosen indices even when all distances are zero.
                index = int(np.argmax(np.where(used, -1.0, nearest)))
            else:
                cdf = np.cumsum(nearest, dtype=np.float64)
                total = cdf[-1]
                if total == 0.0:
                    index = int(np.flatnonzero(~used)[0])
                else:
                    draw = min(float(rng.random()) * total, np.nextafter(total, 0.0))
                    index = int(np.searchsorted(cdf, draw, side="right"))
                    if not 0 <= index < len(E) or used[index]:
                        raise ArithmeticError("invalid weighted center draw")
        return E[selected].copy()

    def _nearest(E, norms, centers):
        # Removing exact duplicate center vectors from distance calculations does
        # not alter the argmin: the surviving IDs are in first-appearance order.
        unique = np.sort(np.unique(centers, axis=0, return_index=True)[1])
        refs = centers[unique]
        ref_norms = _row_squares(refs)
        dist = np.einsum("ij,kj->ik", E, refs, optimize=False)
        dist *= -2.0
        dist += norms[:, None]
        dist += ref_norms[None, :]
        labels = np.argmin(dist, axis=1)
        if len(refs) > 1:
            # The fast norm identity can cancel around zero or near an equality.
            # Re-evaluate close candidates by direct FP64 squared differences and
            # keep labels ordered, so an exact tie goes to the first center.
            best = dist[np.arange(len(E)), labels]
            uncertainty = (256.0 * _EPS) * (norms + np.max(ref_norms))
            nearby = dist <= (best + uncertainty)[:, None]
            for row in np.flatnonzero(np.count_nonzero(nearby, axis=1) > 1):
                contenders = np.flatnonzero(nearby[row])
                diff = refs[contenders] - E[row]
                labels[row] = contenders[np.argmin(_row_squares(diff))]
        return unique[labels]

    def _sse(E, refs, assignment):
        delta = E - refs[assignment]
        value = float(np.sum(_row_squares(delta), dtype=np.float64))
        if not np.isfinite(value):
            raise ValueError("nonfinite FP64 residual SSE")
        return value

    def _one(E, norms, center_count, seed, name):
        start_time = perf_counter()
        centers = _start(E, norms, center_count, seed)
        labels = _nearest(E, norms, centers)
        converged = False
        for steps in range(1, MAX_STEPS + 1):
            mass = np.bincount(labels, minlength=center_count)
            sums = np.zeros((center_count, E.shape[1]), dtype=np.float64)
            np.add.at(sums, labels, E)
            nonempty = mass != 0
            centers[nonempty] = sums[nonempty] / mass[nonempty, None]
            # An empty center stays exactly where it was.
            new_labels = _nearest(E, norms, centers)
            if np.array_equal(new_labels, labels):
                converged = True
                break
            labels = new_labels

        before = _sse(E, centers, labels)
        packed_values = centers.astype("<f2")
        if not np.isfinite(packed_values).all():
            raise ValueError("nonfinite FP16 center after rounding")
        rounded = packed_values.astype(np.float64)
        fixed = _sse(E, rounded, labels)
        assigned = _nearest(E, norms, rounded)
        reassigned = _sse(E, rounded, assigned)
        report = {
            "name": name,
            "seed": seed,
            "seconds": float(perf_counter() - start_time),
            "iterations": steps,
            "converged": converged,
            "used_fp64": int(np.count_nonzero(np.bincount(labels, minlength=center_count))),
            "used_fp16": int(np.count_nonzero(np.bincount(assigned, minlength=center_count))),
            "pre_fp16_sse": before,
            "fp16_fixed_sse": fixed,
            "fp16_reassigned_sse": reassigned,
        }
        return packed_values, assigned.astype(np.uint8), report

    def _input(E):
        raw = np.asarray(E)
        if raw.shape != (ROWS, WIDTH) or raw.dtype.kind not in "fiu":
            raise ValueError("E must be one real numeric matrix of shape (256,64)")
        E = np.ascontiguousarray(raw, dtype=np.float64)
        if not np.isfinite(E).all():
            raise ValueError("E is nonfinite")
        return E

    def _seeds(seeds, count):
        seeds = tuple(seeds)
        if len(seeds) != count or any(
            isinstance(seed, (bool, np.bool_)) or not isinstance(seed, Integral)
            or not 0 <= int(seed) < (1 << 64)
            for seed in seeds
        ):
            raise ValueError(f"expected exactly {count} uint64 PCG64 seeds")
        seeds = tuple(int(seed) for seed in seeds)
        if len(set(seeds)) != count:
            raise ValueError("PCG64 seeds within one local fit must be distinct")
        return seeds

    def _fit_piece(rows, center_count, pair):
        norms = _row_squares(rows)
        if not np.isfinite(norms).all():
            raise ValueError("nonfinite FP64 residual norm")
        winner = None
        reports = []
        for i, (name, seed) in enumerate((
            ("farthest_first", None),
            ("kmeans_pp_1", pair[0]),
            ("kmeans_pp_2", pair[1]),
        )):
            V, t, report = _one(rows, norms, center_count, seed, name)
            reports.append(report)
            score = report["fp16_reassigned_sse"]
            if winner is None or score < winner[0]:
                winner = (score, i, V, t)
        _, i, V, t = winner
        selected = reports[i]
        summary = {field: selected[field] for field in (
            "pre_fp16_sse", "fp16_fixed_sse", "fp16_reassigned_sse", "used_fp16")}
        summary.update(selected_start=selected["name"], selected_index=i,
                       starts=reports, seconds=sum(r["seconds"] for r in reports))
        return V, t, summary

    def fit_rvq(E, seeds):
        """Fit one fixed 256-row block; return <f2[15,64], uint8[256], diagnostics."""
        E = _input(E)
        seeds = _seeds(seeds, 2)
        try:
            with np.errstate(over="raise", invalid="raise"):
                return _fit_piece(E, RVQ_CENTERS, seeds)
        except FloatingPointError as exc:
            raise ValueError("local RVQ exceeded the finite FP64 or FP16 range") from exc

    def fit_pq(E, seeds):
        """Fit both fixed 32-coordinate halves; return <f2[2,13,32], uint8[2,256]."""
        E = _input(E)
        seeds = _seeds(seeds, 4)
        V = np.empty((2, PQ_CENTERS, HALF_WIDTH),dtype="<f2")
        t = np.empty((2, ROWS),dtype=np.uint8)
        halves = []
        try:
            with np.errstate(over="raise", invalid="raise"):
                for i in range(2):
                    start = i * HALF_WIDTH
                    half = np.ascontiguousarray(E[:, start:start+HALF_WIDTH])
                    V[i], t[i], report = _fit_piece(half, PQ_CENTERS, seeds[2*i:2*i+2])
                    halves.append(report)
        except FloatingPointError as exc:
            raise ValueError("local Product VQ exceeded the finite FP64 or FP16 range") from exc

        summary = {field: sum(r[field] for r in halves)
                   for field in ("pre_fp16_sse", "fp16_fixed_sse", "fp16_reassigned_sse")}
        summary.update(halves=halves, used_per_half=[r["used_fp16"] for r in halves],
                       seconds=sum(r["seconds"] for r in halves))
        return V, t, summary
    return SimpleNamespace(fit_rvq=fit_rvq, fit_pq=fit_pq)
localvq = _make_localvq()


# Project legacy codec component; source provenance recorded separately.
def _make_wire():
    import struct

    import numpy as np

    ROWS = 1024

    WIDTH = 64

    BASE_ROWS = 8

    BLOCKS = 4

    BLOCK_ROWS = 256

    PAYLOAD_BYTES = 2176

    SIZE = 10784

    B3, RVQ, SIGN, PQ = range(4)

    MODES = (B3, RVQ, SIGN, PQ)

    B3_USED = 384 + 1536

    _HEADER = struct.Struct("<4s6HB15x")

    _HEADER_FIELDS = (b"L33A", 1, ROWS, WIDTH, BASE_ROWS, BLOCKS, BLOCK_ROWS)

    _MAP_AT = struct.calcsize("<4s6H")

    D_AT = _HEADER.size

    K_AT = D_AT + BASE_ROWS * WIDTH * 2

    BLOCKS_AT = K_AT + ROWS

    _HALF_LE = np.dtype("<f2")

    def _book(values) -> bytes:
        if np.ma.isMaskedArray(values):
            raise TypeError("D must not be a masked array")
        data = np.asarray(values)
        if data.shape != (BASE_ROWS, WIDTH):
            raise ValueError(f"D must have shape ({BASE_ROWS}, {WIDTH})")
        if data.dtype.kind not in "iuf":
            raise TypeError("D must contain real numerical values")
        if not np.isfinite(data).all():
            raise ValueError("D contains nonfinite values")
        with np.errstate(over="ignore", invalid="ignore"):
            half = data.astype(_HALF_LE, order="C", copy=False)
        if not np.isfinite(half).all():
            raise ValueError("D rounds outside finite binary16")
        return half.tobytes(order="C")

    def _ids(values) -> bytes:
        if np.ma.isMaskedArray(values):
            raise TypeError("k must not be a masked array")
        if isinstance(values, (bytes, bytearray)):
            raw = np.frombuffer(values, dtype=np.uint8)
        else:
            raw = np.asarray(values)
        if raw.shape != (ROWS,):
            raise ValueError(f"k must have shape ({ROWS},)")
        if raw.dtype.kind not in "iu":
            raise TypeError("k must contain integer IDs")
        if isinstance(values, (list, tuple)) and any(
                isinstance(i, (bool, np.bool_)) for i in values):
            raise TypeError("k must not contain boolean IDs")
        if np.any(raw < 0) or np.any(raw >= BASE_ROWS):
            raise ValueError("k contains an out-of-range ID")
        return raw.astype(np.uint8, copy=False).tobytes(order="C")

    def _plain_integer(value) -> bool:
        return type(value) is int or isinstance(value, np.integer)

    def _check_payload(mode: int, payload: bytes) -> None:
        if type(payload) is not bytes:
            raise TypeError("payload must be immutable bytes")
        if len(payload) != PAYLOAD_BYTES:
            raise ValueError("incorrect physical payload size")
        if mode == B3 and any(payload[B3_USED:]):
            raise ValueError("nonzero B3 reserved padding")

    def encode(D, k, modes, payloads) -> bytes:
        """Write all four requested fixed-size slices, accounting for all padding."""
        if len(modes) != BLOCKS or len(payloads) != BLOCKS:
            raise ValueError("expected four modes and four physical payloads")
        format_map = 0
        pieces = []
        for index, (mode, payload) in enumerate(zip(modes, payloads)):
            if not _plain_integer(mode):
                raise TypeError("mode must be a non-boolean integer")
            if mode not in MODES:
                raise ValueError("invalid mode")
            mode = int(mode)
            format_map |= mode << (2 * index)
            _check_payload(mode, payload)
            pieces.append(payload)
        blob = b"".join((_HEADER.pack(*_HEADER_FIELDS, format_map), _book(D), _ids(k), *pieces))
        if len(blob) != SIZE:
            raise RuntimeError("incorrect L33A package size")
        return blob

    def _common(blob: bytes) -> tuple[np.ndarray, np.ndarray, tuple[int, ...]]:
        if type(blob) is not bytes:
            raise TypeError("L33A package must be immutable bytes")
        if len(blob) != SIZE:
            raise ValueError("incorrect L33A package size")
        format_map = blob[_MAP_AT]
        if blob[:D_AT] != _HEADER.pack(*_HEADER_FIELDS, format_map):
            raise ValueError("invalid L33A header or reserved bytes")
        book = np.frombuffer(blob, dtype=_HALF_LE, count=BASE_ROWS * WIDTH, offset=D_AT)
        ids = np.frombuffer(blob, dtype=np.uint8, count=ROWS, offset=K_AT)
        if not np.isfinite(book).all():
            raise ValueError("nonfinite common dictionary")
        if np.any(ids >= BASE_ROWS):
            raise ValueError("out-of-range common ID")
        modes = tuple((format_map >> (2 * index)) & 3 for index in range(BLOCKS))
        return book, ids, modes

    def read_block(blob: bytes, b: int) -> tuple[int, bytes]:
        """Get one physical payload; no sibling payload content is inspected."""
        if not _plain_integer(b):
            raise TypeError("block index must be a non-boolean integer")
        if not 0 <= b < BLOCKS:
            raise IndexError("block index outside 0..3")
        b = int(b)
        _, _, modes = _common(blob)
        slot_at = BLOCKS_AT + b * PAYLOAD_BYTES
        payload = blob[slot_at:slot_at + PAYLOAD_BYTES]
        mode = modes[b]
        _check_payload(mode, payload)
        return mode, payload
    return SimpleNamespace(encode=encode, read_block=read_block)
wire = _make_wire()


# Project legacy codec component; source provenance recorded separately.
def _make_local():
    import numpy as np

    from struct import Struct

    def bytes16(a): return np.asarray(a,dtype='<f2').tobytes(order='C')

    def uid(a): return np.asarray(a,dtype=np.uint8).tobytes(order='C')

    def payload_shape(b):
        if type(b) is not bytes or len(b)!=2176: raise ValueError('bad payload size')

    def encode_all(E,seeds):
        if E.shape!=(256,64) or len(seeds)!=6 or not np.isfinite(E).all(): raise ValueError('bad local input')
        _,s,vt=np.linalg.svd(E,full_matrices=False)
        U=vt[:3].copy(); p=np.argmax(np.abs(U),axis=1)
        U*=np.where(U[np.arange(3),p]<0,-1.,1.)[:,None]
        Uh=U.astype('<f2'); uf=Uh.astype('f8')
        gram=uf@uf.T
        if not np.linalg.cond(gram)<=1.e6 or np.linalg.matrix_rank(uf)!=3: raise ValueError('bad local basis')
        A=np.linalg.solve(gram,(E@uf.T).T).T.astype('<f2')
        V,t,_=localvq.fit_rvq(E,seeds[:2])
        s=np.abs(E).reshape(64,256).mean(axis=1).astype('<f2')
        signs=np.packbits(E>=0.,axis=1,bitorder='little')
        pV,pt,_=localvq.fit_pq(E,seeds[2:])
        out=(bytes16(Uh)+bytes16(A)+bytes(256),bytes16(V)+uid(t),bytes16(s)+uid(signs),bytes16(pV)+uid(pt))
        for payload in out: payload_shape(payload)
        return out
    return SimpleNamespace(encode_all=encode_all)
local = _make_local()


# Project legacy codec component; source provenance recorded separately.
def _make_quality_local():
    import math

    from struct import Struct, pack_into

    import numpy as np

    ROWS, WIDTH, BASES, BLOCKS, LOCAL_ROWS = 1024, 64, 8, 4, 256

    LOCAL_BYTES, TOTAL_BYTES, MAP_AT, D_AT, K_AT, PAYLOAD_AT = 2176, 10784, 16, 32, 1056, 2080

    HEADER_PREFIX = Struct("<4s6H").pack(b"L33A",1,ROWS,WIDTH,BASES,BLOCKS,LOCAL_ROWS)

    MODES = ("b3","rvq","sign","pq")

    class WireError(ValueError):
        pass

    def _wire(ok,msg):
        if not ok:
            raise WireError(msg)

    def _half(blob,offset,shape,label):
        arr=np.frombuffer(blob,dtype="<f2",count=math.prod(shape),offset=offset).astype(np.float64).reshape(shape)
        _wire(np.isfinite(arr).all(),f"Nonfinite little-endian binary16 fields: {label}")
        return arr

    def _ids(blob,offset,shape,upper,label):
        a=np.frombuffer(blob,dtype=np.uint8,count=math.prod(shape),offset=offset).reshape(shape)
        _wire(int(a.max())<upper,f"Unrecognized index in {label}")
        return a

    def _mode(mode):
        if type(mode) is int and 0<=mode<len(MODES):
            return MODES[mode]
        _wire(type(mode) is str and mode in MODES,"Unknown local mode (expected b3, rvq, sign, or pq)")
        return mode

    def _payload(mode,payload):
        mode=_mode(mode)
        _wire(type(payload) is bytes and len(payload)==LOCAL_BYTES,"Expected exactly 2176 immutable local payload bytes")
        if mode=="b3":
            # 384 B directions, 1536 B coefficients, 256 B canonical zero padding.
            u=_half(payload,0,(3,WIDTH),"b3 directions")
            a=_half(payload,384,(LOCAL_ROWS,3),"b3 coefficients")
            _wire(not any(payload[1920:]),"Nonzero canonical b3 padding")
            return mode,u,a
        if mode=="rvq":
            v=_half(payload,0,(15,WIDTH),"local RVQ prototypes")
            t=_ids(payload,1920,(LOCAL_ROWS,),15,"local RVQ")
            return mode,v,t
        if mode=="sign":
            scales=_half(payload,0,(LOCAL_ROWS//4,),"local sign scales")
            _wire(np.all(scales>=0),"Negative local sign scale")
            flags=np.frombuffer(payload,dtype=np.uint8,count=LOCAL_ROWS*WIDTH//8,offset=128).reshape(LOCAL_ROWS,WIDTH//8)
            signs=np.unpackbits(flags,axis=1,bitorder="little").astype(np.int8)*2-1
            return mode,scales,signs
        # 1664 B FP16 centres in half-major layout followed by two half-major ID arrays.
        v=_half(payload,0,(2,13,WIDTH//2),"local PQ half centres")
        t=_ids(payload,1664,(2,LOCAL_ROWS),13,"local PQ")
        return mode,v,t

    def _global(blob):
        _wire(type(blob) is bytes and len(blob)==TOTAL_BYTES,"Expected one immutable 10784-byte L33A container")
        _wire(blob[:MAP_AT]==HEADER_PREFIX and not any(blob[MAP_AT+1:D_AT]),
              "Wrong L33A magic, version, shape, or reserved bytes")
        choices=tuple(MODES[(blob[MAP_AT]>>(2*b))&3] for b in range(BLOCKS))
        d=_half(blob,D_AT,(BASES,WIDTH),"global shared base")
        k=_ids(blob,K_AT,(ROWS,),BASES,"global shared base")
        payloads=tuple(blob[PAYLOAD_AT+b*LOCAL_BYTES:PAYLOAD_AT+(b+1)*LOCAL_BYTES] for b in range(BLOCKS))
        _wire(all(len(p)==LOCAL_BYTES for p in payloads),"Invalid fixed local payload offsets")
        return d,k,choices,payloads

    def _residual(meta):
        mode,first,second=meta
        if mode=="b3":return second@first
        if mode=="rvq":return first[second]
        if mode=="sign":return np.repeat(first,4)[:,None]*second
        return np.concatenate((first[0,second[0]],first[1,second[1]]),axis=1)

    def residual(mode,payload):
        """Independent finite local FP64 residual of shape [256,64]."""
        return _residual(_payload(mode,payload))

    def dense(blob):
        """Independent materialized decoded FP64 weights; validation/scoring only."""
        d,k,modes,payloads=_global(blob)
        return d[k]+np.concatenate(tuple(residual(m,p) for m,p in zip(modes,payloads,strict=True)),axis=0)
    return SimpleNamespace(dense=dense, residual=residual)
quality_local = _make_quality_local()


# Project legacy codec component; source provenance recorded separately.
def _make_rwire():
    import struct

    import numpy as np

    ROWS = 1024

    WIDTH = 64

    BASE_ROWS = 8

    BLOCKS = 4

    BLOCK_ROWS = 256

    PAIR_ROWS = 32

    ROUTE_BYTES = 256

    PAYLOAD_BYTES = 2112

    SIZE = 10784

    B3, RVQ, SIGN, PQ = range(4)

    MODES = (B3, RVQ, SIGN, PQ)

    _USED = (384 + 1536, 1792 + 256, 64 + 2048, 1536 + 512)

    _HEADER = struct.Struct("<4s6HB15x")

    _HEADER_FIELDS = (1, ROWS, WIDTH, BASE_ROWS, BLOCKS, BLOCK_ROWS)

    _MAP_AT = struct.calcsize("<4s6H")

    _MAGIC = (b"R34A", b"N34A")

    D_AT = _HEADER.size

    K_AT = D_AT + BASE_ROWS * WIDTH * 2

    ROUTE_AT = K_AT + ROWS

    BLOCKS_AT = ROUTE_AT + ROUTE_BYTES

    _HALF_LE = np.dtype("<f2")

    _SHIFTS = np.array((0, 2, 4, 6), dtype=np.uint8)

    def _fixed_k() -> np.ndarray:
        return np.tile(np.repeat(np.arange(BASE_ROWS, dtype=np.uint8), PAIR_ROWS), BLOCKS)

    def _fixed_route() -> np.ndarray:
        return np.repeat(np.arange(BLOCKS, dtype=np.uint8), BLOCK_ROWS)

    def _book(values) -> bytes:
        if np.ma.isMaskedArray(values):
            raise TypeError("D must not be a masked array")
        data = np.asarray(values)
        if data.shape != (BASE_ROWS, WIDTH):
            raise ValueError(f"D must have shape ({BASE_ROWS}, {WIDTH})")
        if data.dtype.kind not in "iuf":
            raise TypeError("D must contain real numerical values")
        if not np.isfinite(data).all():
            raise ValueError("D contains nonfinite values")
        with np.errstate(over="ignore", invalid="ignore"):
            half = data.astype(_HALF_LE, order="C", copy=False)
        if not np.isfinite(half).all():
            raise ValueError("D rounds outside finite binary16")
        return half.tobytes(order="C")

    def _labels(values, limit: int, name: str) -> np.ndarray:
        if np.ma.isMaskedArray(values):
            raise TypeError(f"{name} must not be a masked array")
        if isinstance(values, (bytes, bytearray)):
            raw = np.frombuffer(values, dtype=np.uint8)
        else:
            raw = np.asarray(values)
        if raw.shape != (ROWS,):
            raise ValueError(f"{name} must have shape ({ROWS},)")
        if raw.dtype.kind not in "iu":
            raise TypeError(f"{name} must contain integer IDs")
        if isinstance(values, (list, tuple)) and any(
                isinstance(i, (bool, np.bool_)) for i in values):
            raise TypeError(f"{name} must not contain boolean IDs")
        if np.any(raw < 0) or np.any(raw >= limit):
            raise ValueError(f"{name} contains an out-of-range ID")
        return raw.astype(np.uint8, copy=False)

    def _check_balance(k: np.ndarray, route: np.ndarray) -> None:
        # Each k must have 128 rows, equivalently 32 rows in each of 4 routes.
        pair = k.astype(np.intp) * BLOCKS + route
        counts = np.bincount(pair, minlength=BASE_ROWS * BLOCKS)
        if not np.all(counts == PAIR_ROWS):
            raise ValueError("expected 32 original rows per (k, route) pair")

    def _plain_integer(value) -> bool:
        return type(value) is int or isinstance(value, np.integer)

    def _check_payload(mode: int, payload: bytes) -> None:
        if type(payload) is not bytes:
            raise TypeError("payload must be immutable bytes")
        if len(payload) != PAYLOAD_BYTES:
            raise ValueError("incorrect physical payload size")
        if any(payload[_USED[mode]:]):
            raise ValueError("nonzero reserved payload padding")

    def encode(D, k, route, modes, payloads, no_route=False) -> bytes:
        """Write all slices. N34A accepts no route, or only its canonical route."""
        if type(no_route) is not bool:
            raise TypeError("no_route must be a bool")
        if len(modes) != BLOCKS or len(payloads) != BLOCKS:
            raise ValueError("expected four modes and four physical payloads")
        ids = _labels(k, BASE_ROWS, "k")
        if no_route:
            if not np.array_equal(ids, _fixed_k()):
                raise ValueError("N34A requires the fixed tiled original k layout")
            if route is not None and not np.array_equal(_labels(route, BLOCKS, "route"), _fixed_route()):
                raise ValueError("N34A has only its implicit original route")
            routing = bytes(ROUTE_BYTES)
        else:
            logical = _labels(route, BLOCKS, "route")
            _check_balance(ids, logical)
            routing = np.bitwise_or.reduce(logical.reshape(-1, 4) << _SHIFTS, axis=1).tobytes()

        format_map = 0
        pieces = []
        for index, (mode, payload) in enumerate(zip(modes, payloads)):
            if not _plain_integer(mode):
                raise TypeError("mode must be a non-boolean integer")
            if mode not in MODES:
                raise ValueError("invalid mode")
            mode = int(mode)
            format_map |= mode << (2 * index)
            _check_payload(mode, payload)
            pieces.append(payload)
        blob = b"".join((_HEADER.pack(_MAGIC[no_route], *_HEADER_FIELDS, format_map), _book(D),
                         ids.tobytes(order="C"), routing, *pieces))
        if len(blob) != SIZE:
            raise RuntimeError("incorrect B3.4 package size")
        return blob

    def _common(blob: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, ...], bool]:
        if type(blob) is not bytes:
            raise TypeError("B3.4 package must be immutable bytes")
        if len(blob) != SIZE:
            raise ValueError("incorrect B3.4 package size")
        magic = blob[:4]
        no_route = magic == _MAGIC[1]
        format_map = blob[_MAP_AT]
        if magic not in _MAGIC or blob[:D_AT] != _HEADER.pack(magic, *_HEADER_FIELDS, format_map):
            raise ValueError("invalid B3.4 header or reserved bytes")
        book = np.frombuffer(blob, dtype=_HALF_LE, count=BASE_ROWS * WIDTH, offset=D_AT)
        ids = np.frombuffer(blob, dtype=np.uint8, count=ROWS, offset=K_AT)
        if not np.isfinite(book).all():
            raise ValueError("nonfinite common dictionary")
        if np.any(ids >= BASE_ROWS):
            raise ValueError("out-of-range common ID")
        packed = np.frombuffer(blob, dtype=np.uint8, count=ROUTE_BYTES, offset=ROUTE_AT)
        if no_route:
            if np.any(packed):
                raise ValueError("nonzero reserved N34A routing bytes")
            if not np.array_equal(ids, _fixed_k()):
                raise ValueError("N34A requires the fixed tiled original k layout")
            route = _fixed_route()
        else:
            route = ((packed[:, None] >> _SHIFTS) & 3).reshape(ROWS)
            _check_balance(ids, route)
        modes = tuple((format_map >> (2 * index)) & 3 for index in range(BLOCKS))
        return book, ids, route, modes, no_route

    def read_block(blob: bytes, b: int) -> tuple[int, bytes]:
        """Read the selected physical payload; no sibling payload bytes inspected."""
        if not _plain_integer(b):
            raise TypeError("block index must be a non-boolean integer")
        if not 0 <= b < BLOCKS:
            raise IndexError("block index outside 0..3")
        b = int(b)
        _, _, _, modes, _ = _common(blob)
        slot_at = BLOCKS_AT + b * PAYLOAD_BYTES
        payload = blob[slot_at:slot_at + PAYLOAD_BYTES]
        mode = modes[b]
        _check_payload(mode, payload)
        return mode, payload

    def order(k, route) -> np.ndarray:
        """Return packed-row -> original-row, route-major, k-major, original tie."""
        ids = _labels(k, BASE_ROWS, "k")
        logical = _labels(route, BLOCKS, "route")
        _check_balance(ids, logical)
        original = np.arange(ROWS, dtype=np.uint16)
        return np.lexsort((original, ids, logical)).astype(np.uint16, copy=False)
    return SimpleNamespace(encode=encode, order=order, read_block=read_block)
rwire = _make_rwire()


# Project legacy codec component; source provenance recorded separately.
def _make_rfit():
    from numbers import Integral

    from time import perf_counter

    import numpy as np

    ROWS, WIDTH, HALF_WIDTH, RVQ_CENTERS, PQ_CENTERS, MAX_STEPS = 256, 64, 32, 14, 12, 12

    _EPS = np.finfo(np.float64).eps

    def _row_squares(a):
        return np.einsum("ij,ij->i", a, a, optimize=False)

    def _distance_to_one(E, center):
        difference = E - center
        return _row_squares(difference)

    def _start(E, norms, center_count, seed):
        """Farthest-first (no seed), or kmeans++ with an independent PCG64."""
        rng = None if seed is None else np.random.Generator(np.random.PCG64(seed))
        first = int(np.argmax(norms)) if rng is None else int(rng.integers(len(E)))
        selected = np.empty(center_count, dtype=np.intp)
        used = np.zeros(len(E), dtype=bool)
        nearest = np.full(len(E), np.inf, dtype=np.float64)
        index = first
        for j in range(center_count):
            selected[j] = index
            used[index] = True
            np.minimum(nearest, _distance_to_one(E, E[index]), out=nearest)
            nearest[index] = 0.0
            if j + 1 == center_count:
                break
            if rng is None:
                # Exclude already chosen indices even when all distances are zero.
                index = int(np.argmax(np.where(used, -1.0, nearest)))
            else:
                cdf = np.cumsum(nearest, dtype=np.float64)
                total = cdf[-1]
                if total == 0.0:
                    index = int(np.flatnonzero(~used)[0])
                else:
                    draw = min(float(rng.random()) * total, np.nextafter(total, 0.0))
                    index = int(np.searchsorted(cdf, draw, side="right"))
                    if not 0 <= index < len(E) or used[index]:
                        raise ArithmeticError("invalid weighted center draw")
        return E[selected].copy()

    def _nearest(E, norms, centers):
        # Removing exact duplicate center vectors from distance calculations does
        # not alter the argmin: the surviving IDs are in first-appearance order.
        unique = np.sort(np.unique(centers, axis=0, return_index=True)[1])
        refs = centers[unique]
        ref_norms = _row_squares(refs)
        dist = np.einsum("ij,kj->ik", E, refs, optimize=False)
        dist *= -2.0
        dist += norms[:, None]
        dist += ref_norms[None, :]
        labels = np.argmin(dist, axis=1)
        if len(refs) > 1:
            # The fast norm identity can cancel around zero or near an equality.
            # Re-evaluate close candidates by direct FP64 squared differences and
            # keep labels ordered, so an exact tie goes to the first center.
            best = dist[np.arange(len(E)), labels]
            uncertainty = (256.0 * _EPS) * (norms + np.max(ref_norms))
            nearby = dist <= (best + uncertainty)[:, None]
            for row in np.flatnonzero(np.count_nonzero(nearby, axis=1) > 1):
                contenders = np.flatnonzero(nearby[row])
                diff = refs[contenders] - E[row]
                labels[row] = contenders[np.argmin(_row_squares(diff))]
        return unique[labels]

    def _sse(E, refs, assignment):
        delta = E - refs[assignment]
        value = float(np.sum(_row_squares(delta), dtype=np.float64))
        if not np.isfinite(value):
            raise ValueError("nonfinite FP64 residual SSE")
        return value

    def _one(E, norms, center_count, seed, name):
        start_time = perf_counter()
        centers = _start(E, norms, center_count, seed)
        labels = _nearest(E, norms, centers)
        converged = False
        for steps in range(1, MAX_STEPS + 1):
            mass = np.bincount(labels, minlength=center_count)
            sums = np.zeros((center_count, E.shape[1]), dtype=np.float64)
            np.add.at(sums, labels, E)
            nonempty = mass != 0
            centers[nonempty] = sums[nonempty] / mass[nonempty, None]
            # An empty center stays exactly where it was.
            new_labels = _nearest(E, norms, centers)
            if np.array_equal(new_labels, labels):
                converged = True
                break
            labels = new_labels

        before = _sse(E, centers, labels)
        packed_values = centers.astype("<f2")
        if not np.isfinite(packed_values).all():
            raise ValueError("nonfinite FP16 center after rounding")
        rounded = packed_values.astype(np.float64)
        fixed = _sse(E, rounded, labels)
        assigned = _nearest(E, norms, rounded)
        reassigned = _sse(E, rounded, assigned)
        report = {
            "name": name,
            "seed": seed,
            "seconds": float(perf_counter() - start_time),
            "iterations": steps,
            "converged": converged,
            "used_fp64": int(np.count_nonzero(np.bincount(labels, minlength=center_count))),
            "used_fp16": int(np.count_nonzero(np.bincount(assigned, minlength=center_count))),
            "pre_fp16_sse": before,
            "fp16_fixed_sse": fixed,
            "fp16_reassigned_sse": reassigned,
        }
        return packed_values, assigned.astype(np.uint8), report

    def _input(E):
        raw = np.asarray(E)
        if raw.shape != (ROWS, WIDTH) or raw.dtype.kind not in "fiu":
            raise ValueError("E must be one real numeric matrix of shape (256,64)")
        E = np.ascontiguousarray(raw, dtype=np.float64)
        if not np.isfinite(E).all():
            raise ValueError("E is nonfinite")
        return E

    def _seeds(seeds, count):
        seeds = tuple(seeds)
        if len(seeds) != count or any(
            isinstance(seed, (bool, np.bool_)) or not isinstance(seed, Integral)
            or not 0 <= int(seed) < (1 << 64)
            for seed in seeds
        ):
            raise ValueError(f"expected exactly {count} uint64 PCG64 seeds")
        seeds = tuple(int(seed) for seed in seeds)
        if len(set(seeds)) != count:
            raise ValueError("PCG64 seeds within one local fit must be distinct")
        return seeds

    def _fit_piece(rows, center_count, pair):
        norms = _row_squares(rows)
        if not np.isfinite(norms).all():
            raise ValueError("nonfinite FP64 residual norm")
        winner = None
        reports = []
        for i, (name, seed) in enumerate((
            ("farthest_first", None),
            ("kmeans_pp_1", pair[0]),
            ("kmeans_pp_2", pair[1]),
        )):
            V, t, report = _one(rows, norms, center_count, seed, name)
            reports.append(report)
            score = report["fp16_reassigned_sse"]
            if winner is None or score < winner[0]:
                winner = (score, i, V, t)
        _, i, V, t = winner
        selected = reports[i]
        summary = {field: selected[field] for field in (
            "pre_fp16_sse", "fp16_fixed_sse", "fp16_reassigned_sse", "used_fp16")}
        summary.update(selected_start=selected["name"], selected_index=i,
                       starts=reports, seconds=sum(r["seconds"] for r in reports))
        return V, t, summary

    def fit_pq(E, seeds):
        """Fit both fixed 32-coordinate halves; return <f2[2,12,32], uint8[2,256]."""
        E = _input(E)
        seeds = _seeds(seeds, 4)
        V = np.empty((2, PQ_CENTERS, HALF_WIDTH),dtype="<f2")
        t = np.empty((2, ROWS),dtype=np.uint8)
        halves = []
        try:
            with np.errstate(over="raise", invalid="raise"):
                for i in range(2):
                    start = i * HALF_WIDTH
                    half = np.ascontiguousarray(E[:, start:start+HALF_WIDTH])
                    V[i], t[i], report = _fit_piece(half, PQ_CENTERS, seeds[2*i:2*i+2])
                    halves.append(report)
        except FloatingPointError as exc:
            raise ValueError("local Product VQ exceeded the finite FP64 or FP16 range") from exc

        summary = {field: sum(r[field] for r in halves)
                   for field in ("pre_fp16_sse", "fp16_fixed_sse", "fp16_reassigned_sse")}
        summary.update(halves=halves, used_per_half=[r["used_fp16"] for r in halves],
                       seconds=sum(r["seconds"] for r in halves))
        return V, t, summary

    PAYLOAD_BYTES = 2112

    def _half_bytes(array):
        rounded = np.asarray(array, dtype="<f2")
        if not np.isfinite(rounded).all():
            raise ValueError("outside finite binary16 range")
        return rounded.tobytes(order="C")

    def _pad(payload: bytes, used: int) -> bytes:
        if len(payload) != used or used > PAYLOAD_BYTES:
            raise AssertionError("incorrect local wire section sizes")
        return payload + bytes(PAYLOAD_BYTES - used)

    def _b3(E) -> bytes:
        """The B3.3 rank-three SVD and LS after rounded FP16 directions."""
        _, _, vt = np.linalg.svd(E, full_matrices=False)
        U = vt[:3].copy()
        piv = np.argmax(np.abs(U), axis=1)
        U *= np.where(U[np.arange(3), piv] < 0.0, -1.0, 1.0)[:, None]
        Uh = U.astype("<f2")
        Uf = Uh.astype(np.float64)
        gram = Uf @ Uf.T
        if not np.linalg.cond(gram) <= 1e6 or np.linalg.matrix_rank(Uf) != 3:
            raise ValueError("low-rank basis is singular or ill-conditioned after FP16 rounding")
        A = np.linalg.solve(gram, (E @ Uf.T).T).T
        return _pad(_half_bytes(Uh) + _half_bytes(A), 1920)

    def encode_all(E, seeds) -> tuple[bytes, bytes, bytes, bytes]:
        """Mode order B3, RVQ14, SIGN8, PQ12; exactly 2112 bytes each."""
        E = _input(E)
        seeds = _seeds(seeds, 6)
        try:
            with np.errstate(over="raise", invalid="raise"):
                b3 = _b3(E)
                V, t, _ = _fit_piece(E, RVQ_CENTERS, seeds[:2])
                rvq = _pad(_half_bytes(V) + t.tobytes(order="C"), 2048)
                scales = np.abs(E).reshape(32, 8 * WIDTH).mean(axis=1, dtype=np.float64)
                signs = np.packbits(E >= 0.0, axis=1, bitorder="little")
                sign = _pad(_half_bytes(scales) + signs.tobytes(order="C"), 2112)
                PV, pt, _ = fit_pq(E, seeds[2:])
                pq = _pad(_half_bytes(PV) + pt.tobytes(order="C"), 2048)
        except (FloatingPointError, np.linalg.LinAlgError) as exc:
            raise ValueError("local fitting exceeded its finite or conditioning contract") from exc
        return b3, rvq, sign, pq
    return SimpleNamespace(encode_all=encode_all)
rfit = _make_rfit()


# Project legacy codec component; source provenance recorded separately.
def _make_rquality():
    import math

    from struct import Struct, pack_into

    import numpy as np

    ROWS, WIDTH, BASES, BLOCKS, LOCAL_ROWS = 1024, 64, 8, 4, 256

    LOCAL_BYTES, TOTAL_BYTES = 2112, 10784

    MAP_AT, D_AT, K_AT, ROUTE_AT, PAYLOAD_AT = 16, 32, 1056, 2080, 2336

    HEADER = Struct("<4s6HB15x")

    MODES = ("b3","rvq","sign","pq")

    class WireError(ValueError):
        pass

    def _wire(ok,msg):
        if not ok:
            raise WireError(msg)

    def _half(haystack,offset,shape,label):
        data=np.frombuffer(haystack,dtype="<f2",count=math.prod(shape),offset=offset).astype(np.float64).reshape(shape)
        _wire(np.isfinite(data).all(),f"Nonfinite binary16 field: {label}")
        return data

    def _ids(haystack,offset,shape,upper,label):
        data=np.frombuffer(haystack,dtype=np.uint8,count=math.prod(shape),offset=offset).reshape(shape)
        _wire(int(data.max())<upper,f"Unrecognized index in {label}")
        return data

    def _mode(mode):
        if type(mode) is int and 0<=mode<len(MODES):
            return MODES[mode]
        _wire(type(mode) is str and mode in MODES,"Unknown local mode (expected b3, rvq, sign, or pq)")
        return mode

    def _payload(mode,payload):
        mode=_mode(mode)
        _wire(type(payload) is bytes and len(payload)==LOCAL_BYTES,"Expected exactly 2112 immutable local payload bytes")
        if mode=="b3":
            u=_half(payload,0,(3,WIDTH),"b3 directions")
            a=_half(payload,384,(LOCAL_ROWS,3),"b3 coefficients")
            _wire(not any(payload[1920:]),"Nonzero canonical b3 padding")
            return mode,u,a
        if mode=="rvq":
            v=_half(payload,0,(14,WIDTH),"local RVQ14 prototypes")
            t=_ids(payload,1792,(LOCAL_ROWS,),14,"local RVQ14")
            _wire(not any(payload[2048:]),"Nonzero canonical RVQ14 padding")
            return mode,v,t
        if mode=="sign":
            scales=_half(payload,0,(LOCAL_ROWS//8,),"local sign8 scales")
            _wire(np.all(scales>=0),"Negative local sign8 scale")
            flags=np.frombuffer(payload,dtype=np.uint8,count=LOCAL_ROWS*WIDTH//8,offset=64).reshape(LOCAL_ROWS,WIDTH//8)
            signs=np.unpackbits(flags,axis=1,bitorder="little").astype(np.int8)*2-1
            return mode,scales,signs
        v=_half(payload,0,(2,12,WIDTH//2),"local PQ12 half centres")
        t=_ids(payload,1536,(2,LOCAL_ROWS),12,"local PQ12")
        _wire(not any(payload[2048:]),"Nonzero canonical PQ12 padding")
        return mode,v,t

    def _global(blob):
        _wire(type(blob) is bytes and len(blob)==TOTAL_BYTES,"Expected one immutable 10784-byte B3.4 container")
        magic=blob[:4]
        fmt=blob[MAP_AT]
        _wire(magic in (b"R34A",b"N34A") and blob[:D_AT]==HEADER.pack(magic,1,ROWS,WIDTH,BASES,BLOCKS,LOCAL_ROWS,fmt),
              "Wrong B3.4 magic, version, shape, or reserved bytes")
        modes=tuple(MODES[(fmt>>(2*b))&3] for b in range(BLOCKS))
        d=_half(blob,D_AT,(BASES,WIDTH),"global shared base")
        k=_ids(blob,K_AT,(ROWS,),BASES,"global shared base")
        routes=np.frombuffer(blob,dtype=np.uint8,count=ROWS//4,offset=ROUTE_AT)
        orig=np.arange(ROWS,dtype=np.intp)
        if magic==b"R34A":
            # Route codes are attached to ORIGINAL rows; low two bits precede high bits.
            bins=((routes[:,None]>>np.array((0,2,4,6),dtype=np.uint8))&3).reshape(-1)
            counts=np.bincount((bins.astype(np.intp)*BASES+k).astype(np.intp),minlength=BLOCKS*BASES)
            _wire(np.all(counts==32),"Unbalanced R34A routes: expected exactly 32 original rows per (bin, base ID)")
            order=np.lexsort((orig,k,bins))  # packed position → original row, bin then base ID then original index
        else:
            _wire(not np.any(routes),"N34A route bytes must be all zero")
            fixed_k=np.tile(np.repeat(np.arange(BASES,dtype=np.uint8),32),BLOCKS)
            _wire(np.array_equal(k,fixed_k),"N34A requires the fixed tiled original k layout")
            order=orig
        pieces=tuple(blob[PAYLOAD_AT+b*LOCAL_BYTES:PAYLOAD_AT+(b+1)*LOCAL_BYTES] for b in range(BLOCKS))
        _wire(all(len(p)==LOCAL_BYTES for p in pieces),"Invalid fixed local payload offsets")
        return magic,d,k,modes,pieces,order

    def _residual(meta):
        mode,first,second=meta
        if mode=="b3":return second@first
        if mode=="rvq":return first[second]
        if mode=="sign":return np.repeat(first,8)[:,None]*second
        return np.concatenate((first[0,second[0]],first[1,second[1]]),axis=1)

    def residual(mode,payload):
        """Independent FP64 [256,64] decoded residual in physical slot order."""
        return _residual(_payload(mode,payload))

    def _decode(d,k,metadata,order):
        recovered=d[k]
        packed=np.concatenate(tuple(_residual(m) for m in metadata),axis=0)
        recovered[order]+=packed
        return recovered

    def dense(blob):
        """Materialize the independent FP64 weights in ORIGINAL row order."""
        _,d,k,modes,payloads,order=_global(blob)
        metadata=tuple(_payload(m,p) for m,p in zip(modes,payloads,strict=True))
        return _decode(d,k,metadata,order)
    return SimpleNamespace(dense=dense, residual=residual)
rquality = _make_rquality()


# Project legacy codec component; source provenance recorded separately.
def _make_route():
    import time

    import numpy as np

    def route_r1(E,k):
        t0=time.perf_counter()
        if E.shape!=(1024,64) or k.shape!=(1024,) or not np.isfinite(E).all(): raise ValueError('bad residual or k')
        n=np.linalg.norm(E,axis=1)
        u=np.divide(E,n[:,None],out=np.zeros_like(E),where=n[:,None]>0)
        sim=u@u.T
        np.square(sim,out=sim)
        np.fill_diagonal(sim,-np.inf)
        similarity=time.perf_counter()-t0
        t=time.perf_counter()
        sim.partition(-16,axis=1)
        top=sim[:,-16:]
        # Stable descending value sum is deterministic even when PCG alternatives tie.
        scores=np.sort(top,axis=1).mean(axis=1)
        scores[n==0]=0.
        labels=np.empty(1024,dtype=np.uint8)
        for i in range(8):
            ix=np.flatnonzero(k==i)
            if ix.size!=128: raise ValueError('unbalanced k')
            sort=ix[np.argsort(scores[ix],kind='stable')]
            labels[sort]=np.repeat(np.arange(4,dtype=np.uint8),32)
        return labels,{'similarity_s':similarity,'top16_sort_and_labels_s':time.perf_counter()-t,
              'similarity_matrix_bytes':int(sim.nbytes),'unit_rows_bytes':int(u.nbytes),
              'scores_bytes':int(scores.nbytes),'route_array_bytes':int(labels.nbytes)}
    return SimpleNamespace(route_r1=route_r1)
route = _make_route()


# Original project local fit body; source provenance recorded separately.
def locals_fit(W,D,k,E,labels,seeds,put,tag):
    t0=time.perf_counter()
    if tag=='full':
        o=np.arange(1024)
        packwire=lambda modes,p:wire.encode(D,k,modes,p)
        readblock=wire.read_block
        res=quality_local.residual
        fit=local.encode_all
    else:
        o=rwire.order(k,labels)
        packwire=lambda modes,p:rwire.encode(D,k,labels,modes,p,no_route=(tag=='no_route'))
        readblock=rwire.read_block
        res=rquality.residual
        fit=rfit.encode_all
    grouped=E[o]
    timer=time.perf_counter()
    payloads=[fit(grouped[i*256:(i+1)*256],seeds[6+6*i:12+6*i]) for i in range(4)]
    fit_wall=time.perf_counter()-timer
    uni=[put(tag+'-u'+str(m),packwire((m,)*4,tuple(p[m] for p in payloads))) for m in range(4)]
    mat=np.empty((4,4),'f8')
    for m,b in enumerate(uni):
        for i in range(4):
            tag0,p=readblock(b,i);sl=slice(256*i,256*(i+1))
            need(tag0==m,'wrong local mode')
            preds=D.astype('f8')[k[o[sl]]]+res(m,p)
            mat[m,i]=sse(preds-W[o[sl]])
    ai=tuple(map(int,np.argmin(mat,axis=0)))
    final=put(tag+'-adaptive',packwire(ai,tuple(readblock(uni[m],i)[1] for i,m in enumerate(ai))))
    # Entire physically reread matrix, same reduction convention across arms.
    final_sse=sse(dense(final)-W)
    need(abs(final_sse-sum(float(mat[m,i]) for i,m in enumerate(ai)))<=1e-8,'local choice physical SSE')
    ui=min(range(4),key=lambda j:sse(dense(uni[j])-W)) if tag=='full' else None
    return final,final_sse,ai,(None if ui is None else uni[ui]),{'fit_s':fit_wall,'prepare_s':time.perf_counter()-t0}
# V27 outer container layout and independent scalar baseline.
# All arms have identical wire lengths including each tile header and outer shape.
_RECORD = 10784
_HEAD = struct.Struct("<4sBIIB18x")       # magic, version, rows, cols, layout 1
_KEYS = ("group_scalar", "best_no_route", "safe_route")
_K = np.tile(np.repeat(np.arange(8,dtype=np.uint8),32),4)
_IDENT = np.repeat(np.arange(4,dtype=np.uint8),256)
_CHEAD = struct.Struct("<4sB27x")
_MIX = 41
def need(ok,msg):
    if not ok: raise ValueError(msg)
def sse(x):
    return float(np.einsum("ij,ij->",x,x,dtype=np.float64,optimize=False))
def _ng(shape):
    if len(shape)!=2 or not all(isinstance(n,numbers.Integral) and 0<int(n)<=0xffffffff for n in shape):
        raise ValueError("two positive uint32 shape dimensions required")
    r,c=map(int,shape)
    return (r*((c+63)//64)+1023)//1024
def byte_budget(shape): return _HEAD.size+_RECORD*_ng(shape)
def _check_input(W):
    a=np.asarray(W)
    if a.ndim!=2 or a.dtype.kind not in "fiu" or not all(a.shape):raise ValueError("expected nonempty real matrix")
    if not np.all(np.isfinite(a)) or np.max(np.abs(a.astype(np.float64)))>65504:raise ValueError("nonfinite/outside finite f16 envelope")
    return a
def _tiles(a):
    rows,cols=a.shape
    count=(cols+63)//64
    for i in range(_ng(a.shape)):
        lo=i*1024; hi=min(lo+1024,rows*count)
        tile=np.zeros((1024,64),dtype=np.float64)
        at=lo
        while at<hi:
            cb,row=divmod(at,rows); n=min(rows-row,hi-at); w=min(64,cols-cb*64)
            tile[at-lo:at-lo+n,:w]=a[row:row+n,cb*64:cb*64+w];at+=n
        yield tile
def _untile(out,i,tile):
    rows,cols=out.shape
    lo=i*1024;hi=min(lo+1024,rows*((cols+63)//64));at=lo
    while at<hi:
        cb,row=divmod(at,rows);n=min(rows-row,hi-at);w=min(64,cols-cb*64)
        out[row:row+n,cb*64:cb*64+w]=tile[at-lo:at-lo+n,:w];at+=n
def _seeds(tile_id):
    # Matrix-independent initialization; same tile index always sees same starts.
    return tuple(int.from_bytes(hashlib.sha256(f"virtual60-v27-seed-v1/{tile_id}/{k}".encode("ascii")).digest()[:8],"little") for k in range(32))
def dense(b):
    tag=b[:4]
    if tag in (b"R34A",b"N34A"):return rquality.dense(b)
    if tag==b"L33A":return quality_local.dense(b)
    if tag==b"SGN1":return quality.dense_decode(b)
    if tag==b"PQV2":return quality_pq.dense(b)
    if tag==b"GQ27":return _scalar_dense(b)
    need(tag in (b"B4D0",b"RVQ0"),"unknown wire tag")
    D,V,A,k,t=metrics._parse(b,"b4" if tag==b"B4D0" else "rvq")
    return D[k]+(A@V if tag==b"B4D0" else V[t])
def _groups(flat,ng):
    # Contiguous groups, sizes differ at most one; no stored range table.
    q,rem=divmod(flat.size,ng)
    start=0
    for count,width in ((rem,q+1),(ng-rem,q)):
        if count:
            end=start+count*width
            yield flat[start:end].reshape(count,width)
            start=end
def _two_centres(x):
    # Enumerate every split of sorted values. Optimal one-dimensional squared
    # error for each split is attained at its two nearest representable means.
    a=np.sort(x,axis=1); n=a.shape[1]; ix=np.arange(1,n,dtype=np.float64)[None,:]
    sums=np.cumsum(a,axis=1); tot=sums[:,-1:]
    l=(sums[:,:-1]/ix).astype("<f2").astype("f8")
    r=((tot-sums[:,:-1])/(n-ix)).astype("<f2").astype("f8")
    # sum(x**2) common across all splits
    obj=l*(ix*l-2*sums[:,:-1])+r*((n-ix)*r-2*(tot-sums[:,:-1]))
    k=np.argmin(obj,axis=1);i=np.arange(len(x))
    return np.column_stack([l[i,k],r[i,k]])
def _indices(x,lev):
    ids=np.zeros(x.shape,dtype=np.uint8)
    for k in range(lev.shape[1]-1): ids+=np.asarray(x>(lev[:,k]+lev[:,k+1])[:,None]*.5,dtype=np.uint8)
    return ids
def _fit4(x):
    # Standard groupwise scalar Lloyd quantization, fixed quantile init and
    # 8 steps, deterministic lower-index ties. No X or language metric.
    ctr=np.sort(x,axis=1)[:,[31,95,159,223]].copy()
    for _ in range(8):
        ids=_indices(x,ctr)
        for k in range(4):
            mask=ids==k;den=mask.sum(axis=1)
            np.divide(np.sum(np.where(mask,x,0.),axis=1),den,out=ctr[:,k],where=den>0)
        ctr.sort(axis=1)
    return ctr.astype("<f2").astype("f8")
def _scalar_candidates(W):
    flat=W.reshape(-1)
    blobs=[]
    for mode,ng in ((1,640),(2,1280)):
        levels=[];bits=[]
        for x in _groups(flat,ng):
            if mode==1:
                lev=_two_centres(x); bit=_indices(x,lev);levels.append(lev)
            else:
                lev=np.mean(np.abs(x),axis=1,keepdims=True).astype("<f2")
                bit=(x>=0);levels.append(lev)
            bits.append(bit.reshape(-1))
        blobs.append(_CHEAD.pack(b"GQ27",mode)+np.concatenate(levels).astype("<f2").tobytes()+np.packbits(np.concatenate(bits),bitorder="little").tobytes())
    x=flat.reshape(256,256); c2=_two_centres(x); c4=_fit4(x);i2=_indices(x,c2);i4=_indices(x,c4)
    d2=np.take_along_axis(c2,i2,axis=1)-x;d4=np.take_along_axis(c4,i4,axis=1)-x
    gains=np.sum(d2*d2,axis=1)-np.sum(d4*d4,axis=1)
    j=np.sort(np.argsort(-gains,kind="stable")[:_MIX]).astype("u1")
    levels=c2.copy();levels[j]=c4[j,:2]; idx=i2.copy();idx[j]=i4[j]
    b=(_CHEAD.pack(b"GQ27",3)+levels.astype("<f2").tobytes()+np.packbits(idx&1,bitorder="little").tobytes()
       +j.tobytes()+c4[j,2:].astype("<f2").tobytes()+np.packbits(idx[j]>>1,axis=1,bitorder="little").tobytes()+bytes(19))
    blobs.append(b)
    need(all(len(a)==_RECORD for a in blobs),"scalar budget mismatch")
    return blobs
def _scalar_fit(W):
    return min(_scalar_candidates(W),key=lambda p:sse(_scalar_dense(p)-W))
def _scalar_dense(b):
    need(type(b) is bytes and len(b)==_RECORD,"bad scalar record size")
    magic,m=_CHEAD.unpack_from(b);need(magic==b"GQ27" and m in (1,2,3) and b[:32]==_CHEAD.pack(magic,m),"bad scalar header")
    if m==3:
        lev=np.frombuffer(b,dtype="<f2",count=512,offset=32).astype("f8").reshape(256,2)
        lo=np.unpackbits(np.frombuffer(b,dtype="u1",count=8192,offset=1056),bitorder="little").reshape(256,256)
        j=np.frombuffer(b,dtype="u1",count=_MIX,offset=9248)
        need(np.all(j[:-1]<j[1:]) and not any(b[-19:]),"invalid scalar upgrade map/padding")
        ext=np.frombuffer(b,dtype="<f2",count=_MIX*2,offset=9248+_MIX).astype("f8").reshape(_MIX,2)
        hi=np.unpackbits(np.frombuffer(b,dtype="u1",count=_MIX*32,offset=9248+_MIX*5),bitorder="little").reshape(_MIX,256)
        table=np.column_stack([lev[j],ext]);need(np.isfinite(lev).all() and np.isfinite(ext).all() and np.all(lev[:,0]<=lev[:,1]) and (np.diff(table,axis=1)>=0).all(),"invalid scalar levels")
        out=np.take_along_axis(lev,lo,axis=1);out[j]=np.take_along_axis(table,lo[j]+2*hi,axis=1)
        return out.reshape(1024,64)
    lev=np.frombuffer(b,dtype="<f2",count=1280,offset=32).astype("f8")
    need(np.isfinite(lev).all(),"invalid scalar levels")
    bits=np.unpackbits(np.frombuffer(b,dtype="u1",offset=2592),bitorder="little")
    lev=lev.reshape(-1,2 if m==1 else 1);off=0;vals=[]
    need((m==1 and np.all(lev[:,0]<=lev[:,1])) or (m==2 and np.all(lev>=0)),"invalid scalar group scale/order")
    for x in _groups(bits,len(lev)):
        h=lev[off:off+len(x)];off+=len(x)
        vals.append((np.take_along_axis(h,x,axis=1) if m==1 else np.where(x!=0,h,-h)).reshape(-1))
    return np.concatenate(vals).reshape(1024,64)
def _b35_arms(W,ss):
    # Exact B3.5 fitting/packed selection per native tile, except explicit all-zero
    # bypass. Unlike the old synthetic generator, W is the full reference precision.
    k=_K;D=np.stack([np.mean(W[k==i],axis=0,dtype=np.float64) for i in range(8)]).astype("<f2")
    E=W-D.astype("f8")[k]; energy=sse(W)
    if energy==0.0:
        zero=sign1.encode(D,E,k);return zero,zero
    o=np.lexsort(tuple(W[:,j] for j in reversed(range(64)))+(k,));inv=np.empty_like(o);inv[o]=np.arange(1024)
    e=E[o];U,A,_=b4_fit.fit(e,energy);V,t,_=rvq_fit.fit(e,ss[:2]);pV,pt,_=product.fit(e,ss[2:6])
    gs=(pack.encode_b4(D,U,A[inv],k),pack.encode_rvq(D,V,k,t[inv]),sign1.encode(D,E,k),pqwire.encode(D,pV,k,pt[:,inv]))
    def cost(b):return sse(dense(b)-W)
    def put(n,b):need(type(b) is bytes and len(b)==_RECORD,"wrong packed record size");return b
    g=min(gs,key=cost)
    full,_,_,uniform,_=locals_fit(W,D,k,E,_IDENT,ss,put,"full")
    # canonical ties choose global first, uniform second, adaptive third; no-route first
    no=min((g,uniform,full),key=cost)
    rr,_=route.route_r1(E,k);r1,*_=locals_fit(W,D,k,E,rr,ss,put,"r1")
    return no,min((no,r1),key=cost)
def fit_methods(W):
    """Fit three separate complete artifacts by W only. Returns dict[str, bytes].
    Matrix mapping: input-column slab 64, then natural rows. Pad only missing axes
    with zeros. Original dimensions uniquely define inverse; no uncharged map.
    Weights as supplied are authoritative (BF16 should be promoted losslessly).
    """
    a=_check_input(W);r,c=map(int,a.shape)
    header=_HEAD.pack(b"V27C",1,r,c,1)
    buf={k:bytearray(header) for k in _KEYS}
    for i,tile in enumerate(_tiles(a)):
        no,safe=_b35_arms(tile,_seeds(i))
        for k,wirebytes in zip(_KEYS,(_scalar_fit(tile),no,safe),strict=True):buf[k].extend(wirebytes)
    out={k:bytes(b) for k,b in buf.items()}
    need(all(len(b)==byte_budget(a.shape) for b in out.values()),"budget fail")
    return out
def _shape(blob):
    need(type(blob) is bytes and len(blob)>=32,"incomplete matrix blob")
    magic,ver,r,c,layout=_HEAD.unpack_from(blob)
    need(magic==b"V27C" and ver==1 and layout==1 and blob[:32]==_HEAD.pack(magic,ver,r,c,layout),"wrong matrix header")
    need(len(blob)==byte_budget((r,c)),"matrix length does not match padded shape")
    return r,c
def decode(blob):
    r,c=_shape(blob);out=np.empty((r,c),dtype=np.float32)
    for i in range(_ng((r,c))):
        off=32+i*_RECORD;t=dense(blob[off:off+_RECORD]);_untile(out,i,t)
    return out
def tile_magics(blob):
    """Diagnostics only; actual decoder uses serialized format tags, not sidecars."""
    r,c=_shape(blob)
    return [blob[32+i*_RECORD:36+i*_RECORD].decode("ascii") for i in range(_ng((r,c)))]
