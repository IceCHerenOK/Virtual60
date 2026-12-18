"""B4.0 one-coefficient interventions on immutable FP16 package copies.

The operational matrix is inferred through evaluate() on every input basis
vector, not by inspecting the implementation's reconstructed matrix. The
analytic check of each column and the independent full-input check use the
declared D[k] + A @ U formula and exact comparisons for the dyadic fixture.
"""

import hashlib
import math
import struct


_INPUTS = 64
_OUTPUTS = 1024
_RANK = 4
_DICTIONARY = 8
_HEADER_BYTES = 32
_D_OFFSET = _HEADER_BYTES
_U_OFFSET = _D_OFFSET + 2 * _DICTIONARY * _INPUTS
_A_OFFSET = _U_OFFSET + 2 * _RANK * _INPUTS
_K_OFFSET = _A_OFFSET + 2 * _OUTPUTS * _RANK
_BLOB_BYTES = _K_OFFSET + _OUTPUTS
_FP16 = struct.Struct("<e")


def _matrix(values, rows, cols, name):
    if len(values) != rows or any(len(row) != cols for row in values):
        raise ValueError(f"{name} must be {rows} x {cols}")


def _require_serialized(blob, matrix, offset, rows, cols, name):
    flat = struct.unpack_from(f"<{rows * cols}e", blob, offset)
    for i, row in enumerate(matrix):
        bits = flat[i * cols:(i + 1) * cols]
        if tuple(row) != bits or any(not math.isfinite(v) for v in bits):
            raise ValueError(f"{name}[{i}] does not match finite serialized FP16 values")


def _sha(blob):
    return hashlib.sha256(blob).hexdigest()


def _patched(blob, offset, delta, label):
    before = _FP16.unpack_from(blob, offset)[0]
    copy = bytearray(blob)
    _FP16.pack_into(copy, offset, before + delta)
    after = _FP16.unpack_from(copy, offset)[0]
    if after - before != delta:
        raise ValueError(f"{label} prescribed delta is not exactly representable")
    copy = bytes(copy)
    edited = [i for i, (old, new) in enumerate(zip(blob, copy)) if old != new]
    if not 1 <= len(edited) <= 2 or any(i not in (offset, offset + 1) for i in edited):
        raise AssertionError(f"{label} edited bytes outside the selected FP16 coefficient")
    return copy, {
        "coefficient": label,
        "coefficient_offset": offset,
        "value_before": before,
        "value_after": after,
        "delta": delta,
        "changed_byte_indices": edited,
        "changed_byte_count": len(edited),
        "patched_sha256": _sha(copy),
    }


def _output(evaluate, blob, x):
    y = tuple(evaluate(blob, list(x)))
    if len(y) != _OUTPUTS or any(not math.isfinite(value) for value in y):
        raise AssertionError("evaluate() must return 1024 finite scalar outputs")
    return y


def _dot(left, right):
    return math.fsum(a * b for a, b in zip(left, right))


def verify(blob, W, U, A, k, D, evaluate, x):
    """Return JSON-able evidence of exact isolated A[0,0] and U[0,0] effects."""
    if type(blob) is not bytes or len(blob) != _BLOB_BYTES:
        raise ValueError("expected an immutable 10784-byte B4.0 package")
    _matrix(W, _OUTPUTS, _INPUTS, "W")
    _matrix(U, _RANK, _INPUTS, "U")
    _matrix(A, _OUTPUTS, _RANK, "A")
    _matrix(D, _DICTIONARY, _INPUTS, "D")
    _require_serialized(blob, D, _D_OFFSET, _DICTIONARY, _INPUTS, "D")
    _require_serialized(blob, U, _U_OFFSET, _RANK, _INPUTS, "U")
    _require_serialized(blob, A, _A_OFFSET, _OUTPUTS, _RANK, "A")
    k = tuple(k)
    if (len(k) != _OUTPUTS or any(type(i) is not int or not 0 <= i < _DICTIONARY for i in k)
            or k != tuple(blob[_K_OFFSET:])):
        raise ValueError("expected 1024 in-range indices matching serialized k")
    x = tuple(x)
    if len(x) != _INPUTS or any(not math.isfinite(value) for value in x):
        raise ValueError("expected a finite 64-element x")
    if any(v == 0 for v in U[0]) or A[0][0] == 0:
        raise ValueError("fixture requires all U[0,j] and A[0,0] to be nonzero")

    # Each helper receives the same original; the changes are not cumulative.
    da, du = 1 / 8, 1 / 16
    changed_a, proof_a = _patched(blob, _A_OFFSET, da, "A[0,0]")
    changed_u, proof_u = _patched(blob, _U_OFFSET, du, "U[0,0]")
    n_weights_a = n_weights_u = 0

    for j in range(_INPUTS):
        basis = [0.0] * _INPUTS
        basis[j] = 1.0
        y = _output(evaluate, blob, basis)
        y_a = _output(evaluate, changed_a, basis)
        y_u = _output(evaluate, changed_u, basis)
        u_col = tuple(U[r][j] for r in range(_RANK))
        for i in range(_OUTPUTS):
            from_formula = math.fsum((D[k[i]][j], _dot(A[i], u_col)))
            if y[i] != W[i][j] or y[i] != from_formula:
                raise AssertionError(f"original basis output != W and formula at ({i},{j})")
            delta_a = da * U[0][j] if i == 0 else 0.0
            delta_u = du * A[i][0] if j == 0 else 0.0
            if y_a[i] - y[i] != delta_a:
                raise AssertionError(f"A[0,0] unexpected weight delta at ({i},{j})")
            if y_u[i] - y[i] != delta_u:
                raise AssertionError(f"U[0,0] unexpected weight delta at ({i},{j})")
            n_weights_a += y_a[i] != y[i]
            n_weights_u += y_u[i] != y[i]

    expected_u = sum(row[0] != 0 for row in A)
    if n_weights_a != _INPUTS or n_weights_u != expected_u:
        raise AssertionError("unexpected number of affected weight locations")

    y = _output(evaluate, blob, x)
    y_a = _output(evaluate, changed_a, x)
    y_u = _output(evaluate, changed_u, x)
    a_effect = da * _dot(U[0], x)
    u_effect = du * x[0]
    n_outputs_a = n_outputs_u = 0
    for i in range(_OUTPUTS):
        if y[i] != _dot(W[i], x):
            raise AssertionError(f"original full-input output != W @ x at row {i}")
        if y_a[i] - y[i] != (a_effect if i == 0 else 0.0):
            raise AssertionError(f"A[0,0] unexpected full-input delta at row {i}")
        if y_u[i] - y[i] != u_effect * A[i][0]:
            raise AssertionError(f"U[0,0] unexpected full-input delta at row {i}")
        n_outputs_a += y_a[i] != y[i]
        n_outputs_u += y_u[i] != y[i]

    proof_a.update(expected_changed_weights=_INPUTS, changed_weights=n_weights_a,
                   changed_outputs=n_outputs_a, support="row 0, all 64 input columns")
    proof_u.update(expected_changed_weights=expected_u, changed_weights=n_weights_u,
                   changed_outputs=n_outputs_u, support="input column 0 only, rows where A[i,0] != 0")
    return {
        "package_bytes": _BLOB_BYTES,
        "original_sha256": _sha(blob),
        "independent_patch_copies": True,
        "arithmetic": "exact dyadic float equality (no tolerance)",
        "basis_columns": _INPUTS,
        "checked_weight_entries_per_patch": _INPUTS * _OUTPUTS,
        "checked_full_input_outputs_per_patch": _OUTPUTS,
        "A": proof_a,
        "U": proof_u,
    }

