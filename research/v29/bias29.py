"""V29 equal-byte constant correction, separate from the frozen V28 modules.

On wire: 64-byte envelope, scalar base, 1536 IEEE little-endian FP16 bias
values. Decode yields (W_base[output,input], b[output], mode) in FP32.
The model must add b after the original projection; b is not a weight column.
Only the separate S_bias base (385120 B) is an equal-budget model comparator.
"""
from __future__ import annotations

import math
import struct
from collections.abc import Mapping

import numpy as np

from v27 import codecs as _v27
from v28 import scalar28 as _s28


SHAPE = _s28.SHAPE
LANGS = ("ru", "en")
TILE_BYTES = (10697,) * 32 + (10696,) * 4
SCALAR_BYTES = 385_120
REDUCED_BYTES = _s28.REDUCED_BYTES
FULL_BYTES = 388_256
DIAGNOSTIC_BYTES = 366_752
BIAS_BYTES = 2 * SHAPE[0]
HEADER = struct.Struct("<8sIIIIIQQ20s")
MAGIC = b"V29BIAS1"
BIAS_ONLY = "bias_only"
SMINUS_BIAS = "sminus_bias"
BLOCK_ROWS = 512
_MATRIX_HEADER = struct.pack("<4sBIIB18x", b"V29S", 1, *SHAPE, 1)
_TILE_HEADER = struct.Struct("<4sBBH24x")
_MODES = {BIAS_ONLY: (1, SCALAR_BYTES, FULL_BYTES),
          SMINUS_BIAS: (2, REDUCED_BYTES, DIAGNOSTIC_BYTES)}
if (sum(TILE_BYTES) + len(_MATRIX_HEADER) != SCALAR_BYTES or HEADER.size != 64
        or any(base + HEADER.size + BIAS_BYTES != full for _, base, full in _MODES.values())):
    raise RuntimeError("V29 scalar/bias wire budget changed")


class _Spec(_s28._Spec):
    @property
    def header(self):
        return _TILE_HEADER.pack(b"GQ29", self.mode, self.variant, self.count)


def _tile_specs(cap):
    if cap not in (10697, 10696):
        raise ValueError("unrecognized S_bias tile length")
    budget = cap - 32 - 8192
    return (_Spec(1, 0, budget // 4), _Spec(1, 1, 384),
            _Spec(2, 0, budget // 2), _Spec(2, 1, 768),
            _Spec(3, 0, (budget - 4*256) // 37), _Spec(3, 1, 20))


def _tile_candidates(W, cap):
    # Identical weighting, grouping and FP16-level fitting as V28.0; only six
    # registered counts (and wire magic) differ from the frozen sibling module.
    flat = W.reshape(-1)
    mixed = None
    for spec in _tile_specs(cap):
        if spec.mode in (1, 2):
            levels, bits = [], []
            for x in _v27._groups(flat, spec.count):
                if spec.mode == 1:
                    lev = _v27._two_centres(x)
                    bits.append(_v27._indices(x, lev).reshape(-1))
                else:
                    lev = np.mean(np.abs(x), axis=1, keepdims=True).astype("<f2")
                    bits.append((x >= 0).reshape(-1))
                levels.append(lev)
            parts = (np.concatenate(levels).astype("<f2").tobytes(),
                     np.packbits(np.concatenate(bits), bitorder="little").tobytes())
        else:
            if mixed is None:
                x = flat.reshape(256, 256)
                c2, c4 = _v27._two_centres(x), _v27._fit4(x)
                i2, i4 = _v27._indices(x, c2), _v27._indices(x, c4)
                d2 = np.take_along_axis(c2, i2, axis=1) - x
                d4 = np.take_along_axis(c4, i4, axis=1) - x
                gains = np.sum(d2*d2, axis=1) - np.sum(d4*d4, axis=1)
                mixed = c2, c4, i2, i4, np.argsort(-gains, kind="stable")
            c2, c4, i2, i4, order = mixed
            upgrade = np.sort(order[:spec.count]).astype("u1")
            levels, idx = c2.copy(), i2.copy()
            levels[upgrade], idx[upgrade] = c4[upgrade, :2], i4[upgrade]
            parts = (levels.astype("<f2").tobytes(),
                     np.packbits(idx & 1, bitorder="little").tobytes(),
                     upgrade.tobytes(), c4[upgrade, 2:].astype("<f2").tobytes(),
                     np.packbits(idx[upgrade] >> 1, axis=1, bitorder="little").tobytes())
        yield spec, _s28._fixed_wire(spec, cap, *parts)


def _tile_read(b, cap):
    if type(b) is not bytes or len(b) != cap:
        raise ValueError("wrong S_bias tile byte length")
    spec = next((s for s in _tile_specs(cap) if b[:32] == s.header), None)
    if spec is None:
        raise ValueError("wrong S_bias tile mode, count, magic or header reserve")
    m = spec.accounting(cap)
    if any(b[m["used_bytes"]:]):
        raise ValueError("nonzero S_bias tile padding")
    lv_end = 32 + m["base_levels_bytes"]
    levels = np.frombuffer(b[32:lv_end], dtype="<f2").astype("f8")
    if not np.isfinite(levels).all():
        raise ValueError("nonfinite S_bias levels")
    lo_end = lv_end + 8192
    lo = np.unpackbits(np.frombuffer(b[lv_end:lo_end], dtype="u1"), bitorder="little")
    if spec.mode == 3:
        n = spec.count
        levels = levels.reshape(256, 2)
        if np.any(levels[:, 0] > levels[:, 1]):
            raise ValueError("unsorted S_bias mixed levels")
        upgrade = np.frombuffer(b[lo_end:lo_end+n], dtype="u1")
        if np.any(upgrade[:-1] >= upgrade[1:]):
            raise ValueError("noncanonical S_bias mixed map")
        ext = np.frombuffer(b[lo_end+n:lo_end+5*n], dtype="<f2").astype("f8").reshape(n, 2)
        table = np.column_stack((levels[upgrade], ext))
        if not np.isfinite(ext).all() or np.any(np.diff(table, axis=1) < 0):
            raise ValueError("nonfinite or unsorted S_bias mixed extra levels")
        hi = np.unpackbits(np.frombuffer(b[lo_end+5*n:lo_end+37*n], dtype="u1"),
                           bitorder="little").reshape(n, 256)
        lo = lo.reshape(256, 256)
        out = np.take_along_axis(levels, lo, axis=1)
        out[upgrade] = np.take_along_axis(table, lo[upgrade] + 2*hi, axis=1)
    else:
        levels = levels.reshape(spec.count, 2 if spec.mode == 1 else 1)
        if spec.mode == 1 and np.any(levels[:, 0] > levels[:, 1]):
            raise ValueError("unsorted S_bias affine levels")
        if spec.mode == 2 and np.any(levels < 0):
            raise ValueError("negative S_bias symmetric scale")
        at, pieces = 0, []
        for bits in _v27._groups(lo, spec.count):
            h = levels[at:at+len(bits)]
            at += len(bits)
            vals = np.take_along_axis(h, bits, axis=1) if spec.mode == 1 else np.where(bits, h, -h)
            pieces.append(vals.reshape(-1))
        out = np.concatenate(pieces)
    return spec, out.reshape(_s28.TILE_SHAPE)


def fit_bias_scalar(W):
    """Produce strict 385120 B S_bias artifact; select each tile only on W-SSE."""
    w = _s28._input(W)
    output = [_MATRIX_HEADER]
    energy = sse = 0.
    accounting = {"header_bytes": len(_MATRIX_HEADER), "used_bytes": len(_MATRIX_HEADER),
                  "reserved_bytes": 0, "bytes": len(_MATRIX_HEADER)}
    by_tile = []
    for i, (tile, cap) in enumerate(zip(_v27._tiles(w), TILE_BYTES, strict=True)):
        energy += _v27.sse(tile)
        choices = []
        for spec, b in _tile_candidates(tile, cap):
            actual, values = _tile_read(b, cap)
            if spec != actual:
                raise RuntimeError("S_bias record changed under serialization")
            rows = dict(spec.accounting(cap), name=spec.name, count=spec.count,
                        sse=_v27.sse(values - tile))
            choices.append((rows, b))
        # Stable min chooses family order then max before grid on exact ties.
        selected, data = min(choices, key=lambda a: a[0]["sse"])
        sse += selected["sse"]
        for k, n in selected.items():
            if k not in ("name", "count", "sse"):
                accounting[k] = accounting.get(k, 0) + n
        by_tile.append({"tile": i, "selected": selected["name"],
                        "candidates": [row for row, _ in choices]})
        output.append(data)
    blob = b"".join(output)
    if len(blob) != SCALAR_BYTES or accounting["bytes"] != len(blob) or (
            accounting["used_bytes"] + accounting["reserved_bytes"] != len(blob)):
        raise RuntimeError("S_bias matrix wire accounting mismatch")
    return blob, {"bytes": len(blob), "outer_header_bytes": len(_MATRIX_HEADER), "weight_energy": energy,
                  "selected_sse": sse, "selected_ew": sse / energy if energy != 0. else None,
                  "selected_accounting": accounting, "tiles": by_tile}


def decode_bias_scalar(blob):
    if type(blob) is not bytes or len(blob) != SCALAR_BYTES or blob[:32] != _MATRIX_HEADER:
        raise ValueError("noncanonical S_bias matrix header or wrong total length")
    out = np.empty(SHAPE, dtype="f4")
    at = 32
    for i, n in enumerate(TILE_BYTES):
        _, block = _tile_read(blob[at:at+n], n)
        _v27._untile(out, i, block)
        at += n
    return out


def _base_kind(blob):
    if type(blob) is bytes:
        if len(blob) == SCALAR_BYTES:
            return BIAS_ONLY, decode_bias_scalar
        if len(blob) == REDUCED_BYTES:
            return SMINUS_BIAS, _s28.decode_reduced
    raise ValueError("unrecognized V29 bias base length")


def _numeric(x, name, *, ndim, shape=None):
    if np.ma.isMaskedArray(x):
        raise ValueError(f"{name} cannot be masked")
    a = np.asarray(x)
    if a.ndim != ndim or not a.size or a.dtype.kind not in "fiu" or (shape is not None and a.shape != shape):
        raise ValueError(f"wrong shape or value type for {name}")
    a = a.astype("f8", copy=False)
    if not np.isfinite(a).all():
        raise ValueError(f"nonfinite {name}")
    return a


def _wrap(base, mode, bias):
    b = _numeric(bias, "bias", ndim=1, shape=(SHAPE[0],))
    with np.errstate(over="ignore", invalid="ignore"):
        half = b.astype("<f2")
    if not np.isfinite(half).all():
        raise ValueError("cannot represent V29 bias as finite FP16")
    code, length, total = _MODES[mode]
    head = HEADER.pack(MAGIC, 1, *SHAPE, code, SHAPE[0], length, BIAS_BYTES, bytes(20))
    blob = head + base + half.tobytes()
    if len(blob) != total:
        raise RuntimeError("unexpected V29 correction byte size")
    return blob


def pack_bias(base, bias):
    """Serialize a supplied b; strictly validate the entire embedded base."""
    mode, decoder = _base_kind(base)
    decoder(base)
    return _wrap(base, mode, bias)


def decode_bias(blob):
    if type(blob) is not bytes or len(blob) not in (FULL_BYTES, DIAGNOSTIC_BYTES):
        raise ValueError("wrong V29 bias artifact byte length")
    _, _, _, _, code, _, _, _, _ = HEADER.unpack_from(blob)
    for name, (m, base_len, total) in _MODES.items():
        if m == code:
            mode = name
            break
    else:
        raise ValueError("unknown V29 bias mode")
    want = HEADER.pack(MAGIC, 1, *SHAPE, code, SHAPE[0], base_len, BIAS_BYTES, bytes(20))
    if len(blob) != total or blob[:HEADER.size] != want:
        raise ValueError("wrong V29 bias shape, mode, version, lengths or reserve")
    end = HEADER.size + base_len
    b = np.frombuffer(blob, dtype="<f2", count=SHAPE[0], offset=end).astype("f4")
    if not np.isfinite(b).all():
        raise ValueError("nonfinite serialized V29 bias")
    read_mode, decoder = _base_kind(blob[HEADER.size:end])
    if read_mode != mode:
        raise ValueError("V29 bias base mode mismatch")
    return decoder(blob[HEADER.size:end]), b, mode


def _weights(W, base):
    w = _numeric(W, "reference", ndim=2)
    r = w - _numeric(base, "decoded base", ndim=2, shape=w.shape)
    if not np.isfinite(r).all():
        raise ValueError("nonfinite reference residual")
    return w, r


def _project(w, r, X, name):
    x = _numeric(X, f"{name} activations", ndim=2)
    count, width = x.shape
    if width != w.shape[1]:
        raise ValueError(f"wrong activation width for {name}")
    den, y = [], np.empty((count, w.shape[0]), dtype="f8")
    for lo in range(0, count, BLOCK_ROWS):
        hi = lo + BLOCK_ROWS
        den.append(_v27.sse(x[lo:hi] @ w.T))
        y[lo:hi] = x[lo:hi] @ r.T
    d = math.fsum(den)
    if not math.isfinite(d) or d <= 0. or not np.isfinite(y).all():
        raise ValueError(f"{name} must have positive finite reference energy and finite output residual")
    return {"y": y, "sum": y.sum(axis=0, dtype="f8"), "energy": d}


def _state(W, base, activations):
    w, r = _weights(W, base)
    if not isinstance(activations, Mapping) or set(activations) != set(LANGS):
        raise ValueError("calibration or diagnostic activations require ru and en")
    return {lang: _project(w, r, activations[lang], lang) for lang in LANGS}


def _optimal(by_lang):
    # Multiplying all inverse-D weights by min(D) cancels from the ratio
    # and avoids overflow for small, still positive denominators.
    floor = min(row["energy"] for row in by_lang.values())
    denom = math.fsum(len(row["y"]) * (floor / row["energy"]) for row in by_lang.values())
    b = sum((floor / row["energy"]) * row["sum"] for row in by_lang.values()) / denom
    if not np.isfinite(b).all():
        raise ValueError("nonfinite fitted V29 bias")
    return b


def fit_constant(W, base_decoded, calibration):
    """FP64 mathematical optimum. Only inputs designated calibration may fit."""
    return _optimal(_state(W, base_decoded, calibration))


def _one_moment(v, b, name):
    bb = float(np.dot(b, b))
    y, d = v["y"], v["energy"]
    n = len(y)
    uncentered = _v27.sse(y)
    centered = math.fsum(_v27.sse(y[lo:lo+BLOCK_ROWS] - b) for lo in range(0, n, BLOCK_ROWS))
    bias_energy = n * bb
    cross = 2. * float(np.dot(b, v["sum"] - n*b))
    difference = uncentered - math.fsum((centered, bias_energy, cross))
    tol = 1e-12 + 5e-11 * max(uncentered, centered, bias_energy, abs(cross))
    out = {"n_positions": n, "energy": d, "uncentered_sse": uncentered,
           "centered_sse": centered, "bias_energy": bias_energy, "cross": cross,
           "identity_error": difference, "uncentered_ex": uncentered / d, "centered_ex": centered / d}
    if not all(map(math.isfinite, out.values())) or abs(difference) > tol:
        raise ValueError(f"{name} centered residual identity failed")
    return out


def _moments(state, bias):
    n_outputs = next(iter(state.values()))["y"].shape[1]
    b = _numeric(bias, "fixed bias", ndim=1, shape=(n_outputs,))
    bb = float(np.dot(b, b))
    rows = {lang: _one_moment(v, b, lang) for lang, v in state.items()}
    result = {"by_lang": rows, "units": "fraction", "b_norm2": bb}
    for key in ("uncentered_ex", "centered_ex"):
        result[key+"_macro"] = math.fsum(.5 * row[key] for row in rows.values())
    for key in ("bias_energy", "cross", "identity_error"):
        result[key+"_macro"] = math.fsum(.5 * row[key] / row["energy"] for row in rows.values())
    if not all(math.isfinite(v) for k, v in result.items() if k not in ("by_lang", "units")):
        raise ValueError("nonfinite normalized V29 bias moments")
    return result


def centered_moments(W, base_decoded, activations, b):
    """Measure fixed (not refit) b, including signed cross term on heldout."""
    return _moments(_state(W, base_decoded, activations), b)


def measure_one(W, base_decoded, X, b):
    """Return one document's raw layer-level moments, retaining no activations.

    Aggregate its centered/uncentered SSE, energy, bias_energy and cross by
    sums within each language first; only then take ratios and macro averages.
    """
    w, r = _weights(W, base_decoded)
    b = _numeric(b, "fixed bias", ndim=1, shape=(w.shape[0],))
    return _one_moment(_project(w, r, X, "document"), b, "document")


def fit_bias(W, base_blob, calibration):
    """Fit on calibration and return one strict envelope plus scalar moments.

    The historical S− input is accepted only as the separately tagged lower-
    budget S−+bias diagnostic, not as the primary model's Bias-only comparator.
    """
    w = _s28._input(W)
    mode, decoder = _base_kind(base_blob)
    base = decoder(base_blob)
    state = _state(w, base, calibration)
    optimal = _optimal(state)
    blob = _wrap(base_blob, mode, optimal)
    reloaded, b, mode_read = decode_bias(blob)
    if mode_read != mode or not np.array_equal(reloaded, base):
        raise RuntimeError("V29 bias base changed under actual decode")
    zero = _moments(state, np.zeros(SHAPE[0]))
    ideal = _moments(state, optimal)
    packed = _moments(state, b)
    if abs(ideal["cross_macro"]) > 1e-12 + 5e-11 * ideal["uncentered_ex_macro"]:
        raise ValueError("FP64 calibration bias is not the macro-optimal center")
    effect = packed["centered_ex_macro"] - ideal["centered_ex_macro"]
    return blob, {"bytes": len(blob), "header_bytes": HEADER.size, "bias_bytes": BIAS_BYTES,
                  "base_bytes": len(base_blob), "mode": mode, "equal_budget": mode == BIAS_ONLY,
                  "calibration_no_bias": zero, "calibration_ideal": ideal,
                  "calibration_packed": packed, "fp16_loss_ex_macro": effect}
