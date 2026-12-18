"""V28.0 wire-exact reduced scalar and independent reproduction of full V27 S.

All fitting and selection are functions of W alone. The six fixed candidates
per tile use the original V27 contiguous grouping, FP16 levels, bit order and
fit routines. Layout 1 is V27's 64-column slab, then row-major within its tiles.
Only the registered 1536 by 1536 shape may use this V28.0 wire format.
"""
import hashlib
import hmac
import re
import struct
from dataclasses import dataclass

import numpy as np

from v27 import codecs as _v27


SHAPE = (1536, 1536)
TILE_SHAPE = (1024, 64)
TILE_BYTES = (10100,) * 20 + (10099,) * 16
_HEAD = struct.Struct("<4sBIIB18x")       # magic, version, rows, columns, layout
_HEADER = _HEAD.pack(b"V28S", 1, *SHAPE, 1)
_LEGACY_HEADER = _HEAD.pack(b"V27C", 1, *SHAPE, 1)
_RECORD = struct.Struct("<4sBBH24x")     # magic, family, variant, count
_BIT_PLANE = 8192
_FAMILIES = ("affine", "symmetric", "mixed")
REDUCED_BYTES = _HEAD.size + sum(TILE_BYTES)
FULL_BYTES = _v27.byte_budget(SHAPE)
if (REDUCED_BYTES, FULL_BYTES, len(TILE_BYTES), _RECORD.size) != (363616, 388256, 36, 32):
    raise RuntimeError("V28.0 budget or layout changed")


@dataclass(frozen=True)
class _Spec:
    mode: int
    variant: int
    count: int

    @property
    def family(self):
        return _FAMILIES[self.mode - 1]

    @property
    def name(self):
        return self.family + ("_max" if self.variant == 0 else "_grid")

    @property
    def header(self):
        return _RECORD.pack(b"GQ28", self.mode, self.variant, self.count)

    def accounting(self, cap):
        breakdown = {
            "header_bytes": _RECORD.size,
            "base_levels_bytes": 4 * self.count if self.mode == 1 else (
                2 * self.count if self.mode == 2 else 4 * 256),
            "low_bits_bytes": _BIT_PLANE,
            "upgrade_map_bytes": self.count if self.mode == 3 else 0,
            "extra_levels_bytes": 4 * self.count if self.mode == 3 else 0,
            "high_bits_bytes": 32 * self.count if self.mode == 3 else 0,
        }
        used = sum(breakdown.values())
        if used > cap:
            raise RuntimeError("candidate no longer fits V28.0 tile budget")
        return dict(breakdown, used_bytes=used, reserved_bytes=cap - used, bytes=cap)


def _specs(cap):
    if cap not in (10100, 10099):
        raise ValueError("unregistered V28.0 tile size")
    budget = cap - _RECORD.size - _BIT_PLANE
    # Canonical tie-break first by original V27 family, then max before grid.
    return (_Spec(1, 0, budget // 4), _Spec(1, 1, 384),
            _Spec(2, 0, budget // 2), _Spec(2, 1, 768),
            _Spec(3, 0, (budget - 4 * 256) // 37), _Spec(3, 1, 20))


def _input(W):
    if np.ma.isMaskedArray(W):
        raise ValueError("weights cannot be masked")
    a = _v27._check_input(W)
    if a.shape != SHAPE:
        raise ValueError("V28.0 requires exactly one 1536x1536 weight matrix")
    return a


def _fixed_wire(spec, cap, *fields):
    meta = spec.accounting(cap)
    b = b"".join((spec.header, *fields))
    if len(b) != meta["used_bytes"]:
        raise RuntimeError("V28.0 scalar fields do not match registered sizes")
    return b + bytes(meta["reserved_bytes"])


def _tile_candidates(W, cap):
    flat = W.reshape(-1)
    mixed = None
    for spec in _specs(cap):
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
            yield spec, _fixed_wire(
                spec, cap, np.concatenate(levels).astype("<f2").tobytes(),
                np.packbits(np.concatenate(bits), bitorder="little").tobytes())
            continue
        if mixed is None:
            x = flat.reshape(256, 256)
            c2, c4 = _v27._two_centres(x), _v27._fit4(x)
            i2, i4 = _v27._indices(x, c2), _v27._indices(x, c4)
            d2 = np.take_along_axis(c2, i2, axis=1) - x
            d4 = np.take_along_axis(c4, i4, axis=1) - x
            gains = np.sum(d2 * d2, axis=1) - np.sum(d4 * d4, axis=1)
            order = np.argsort(-gains, kind="stable")
            mixed = c2, c4, i2, i4, order
        c2, c4, i2, i4, order = mixed
        upgrade = np.sort(order[:spec.count]).astype("u1")
        levels, idx = c2.copy(), i2.copy()
        levels[upgrade], idx[upgrade] = c4[upgrade, :2], i4[upgrade]
        yield spec, _fixed_wire(
            spec, cap, levels.astype("<f2").tobytes(),
            np.packbits(idx & 1, bitorder="little").tobytes(), upgrade.tobytes(),
            c4[upgrade, 2:].astype("<f2").tobytes(),
            np.packbits(idx[upgrade] >> 1, axis=1, bitorder="little").tobytes())


def _read_tile(b, cap):
    if type(b) is not bytes or len(b) != cap:
        raise ValueError("bad V28.0 tile byte length")
    spec = next((s for s in _specs(cap) if b[:_RECORD.size] == s.header), None)
    if spec is None:
        raise ValueError("unrecognized V28.0 tile header or nonzero reserved field")
    accounting = spec.accounting(cap)
    if any(b[accounting["used_bytes"]:]):
        raise ValueError("nonzero V28.0 tile trailing reserve")
    lev_bytes = accounting["base_levels_bytes"]
    levels = np.frombuffer(b, dtype="<f2", count=lev_bytes // 2, offset=_RECORD.size)
    if not np.isfinite(levels).all():
        raise ValueError("nonfinite V28.0 base levels")
    lo = np.unpackbits(
        np.frombuffer(b, dtype="u1", count=_BIT_PLANE, offset=_RECORD.size + lev_bytes),
        bitorder="little")
    if spec.mode == 3:
        levels = levels.astype("f8").reshape(256, 2)
        if np.any(levels[:, 0] > levels[:, 1]):
            raise ValueError("unsorted V28.0 mixed base levels")
        count = spec.count
        offset = _RECORD.size + lev_bytes + _BIT_PLANE
        upgrade = np.frombuffer(b, dtype="u1", count=count, offset=offset)
        if not np.all(upgrade[:-1] < upgrade[1:]):
            raise ValueError("unordered or duplicate V28.0 mixed upgrade IDs")
        ext = np.frombuffer(b, dtype="<f2", count=2 * count, offset=offset + count)
        if not np.isfinite(ext).all():
            raise ValueError("nonfinite V28.0 mixed additional levels")
        table = np.column_stack((levels[upgrade], ext.astype("f8").reshape(count, 2)))
        if np.any(np.diff(table, axis=1) < 0):
            raise ValueError("unsorted V28.0 mixed additional levels")
        hi = np.unpackbits(
            np.frombuffer(b, dtype="u1", count=32 * count, offset=offset + 5 * count),
            bitorder="little").reshape(count, 256)
        lo = lo.reshape(256, 256)
        out = np.take_along_axis(levels, lo, axis=1)
        out[upgrade] = np.take_along_axis(table, lo[upgrade] + 2 * hi, axis=1)
        return spec, out.reshape(TILE_SHAPE)
    levels = levels.astype("f8").reshape(spec.count, 2 if spec.mode == 1 else 1)
    if spec.mode == 1 and np.any(levels[:, 0] > levels[:, 1]):
        raise ValueError("unsorted V28.0 affine levels")
    if spec.mode == 2 and np.any(levels < 0):
        raise ValueError("negative V28.0 symmetric scale")
    out, at = [], 0
    for bits in _v27._groups(lo, spec.count):
        h = levels[at:at + len(bits)]
        at += len(bits)
        x = np.take_along_axis(h, bits, axis=1) if spec.mode == 1 else np.where(bits, h, -h)
        out.append(x.reshape(-1))
    return spec, np.concatenate(out).reshape(TILE_SHAPE)


def _ratio(sse, energy):
    return sse / energy if energy != 0. else None


def _select_tile(W, cap):
    energy = _v27.sse(W)
    reports = []
    winner = None
    for spec, b in _tile_candidates(W, cap):
        parsed, restored = _read_tile(b, cap)
        if spec != parsed:
            raise RuntimeError("V28.0 scalar mode did not survive round-trip")
        sse = _v27.sse(restored - W)
        reports.append(dict(spec.accounting(cap), name=spec.name, family=spec.family,
                            count=spec.count, sse=sse, ew=_ratio(sse, energy)))
        if winner is None or sse < winner[0]:
            winner = (sse, spec.name, b)
    return winner, energy, reports


def fit_reduced(W):
    """Return one immutable S− blob and W-only JSON-serializable fit diagnostics.

    Candidate summaries are the same fixed mode applied to every tile; family
    summaries allow per-tile choice only between that family's two candidates.
    Both include the shared 32-byte matrix header in total bytes.
    """
    a = _input(W)
    records, tiles, candidates, families = [], [], {}, {}
    selected_sse = energy = 0.
    selected_accounting = {"header_bytes": _HEAD.size, "used_bytes": _HEAD.size,
                           "reserved_bytes": 0, "bytes": _HEAD.size}

    def accumulate(holder, key, report):
        dest = holder.setdefault(
            key, {"header_bytes": _HEAD.size, "used_bytes": _HEAD.size,
                  "reserved_bytes": 0, "bytes": _HEAD.size, "sse": 0.})
        for field in ("header_bytes", "base_levels_bytes", "low_bits_bytes",
                      "upgrade_map_bytes", "extra_levels_bytes", "high_bits_bytes",
                      "used_bytes", "reserved_bytes", "bytes", "sse"):
            dest[field] = dest.get(field, 0) + report[field]

    selected_summary = {"selected": selected_accounting}
    for i, (tile, cap) in enumerate(zip(_v27._tiles(a), TILE_BYTES, strict=True)):
        (score, mode, b), e, rows = _select_tile(tile, cap)
        records.append(b)
        selected_sse += score
        energy += e
        tiles.append({"tile": i, "bytes": cap, "weight_energy": e,
                      "selected": mode, "candidates": rows})
        accumulate(selected_summary, "selected", next(x for x in rows if x["name"] == mode))
        for r in rows:
            accumulate(candidates, r["name"], r)
        for f in _FAMILIES:
            accumulate(families, f, min((r for r in rows if r["family"] == f), key=lambda r: r["sse"]))
    blob = _HEADER + b"".join(records)
    if len(blob) != REDUCED_BYTES:
        raise RuntimeError("V28.0 reduced control size mismatch")
    for row in [selected_accounting, *candidates.values(), *families.values()]:
        if row["bytes"] != REDUCED_BYTES or row["bytes"] != row["used_bytes"] + row["reserved_bytes"]:
            raise RuntimeError("V28.0 reduced control accounting mismatch")
        row["ew"] = _ratio(row["sse"], energy)
    return blob, {"bytes": len(blob), "outer_header_bytes": _HEAD.size,
                  "selected_sse": selected_sse, "weight_energy": energy,
                  "selected_ew": _ratio(selected_sse, energy), "selected_accounting": selected_accounting,
                  "candidates": candidates, "families": families, "tiles": tiles}


def decode_reduced(blob):
    """Decode a stand-alone V28.0 S− blob with strict EOF and canonical reserves."""
    if type(blob) is not bytes or len(blob) != REDUCED_BYTES or blob[:_HEAD.size] != _HEADER:
        raise ValueError("bad V28.0 reduced matrix header or byte length")
    out = np.empty(SHAPE, dtype=np.float32)
    at = _HEAD.size
    for i, width in enumerate(TILE_BYTES):
        _, tile = _read_tile(blob[at:at+width], width)
        _v27._untile(out, i, tile)
        at += width
    return out


def fit_full(W, *, expected_sha256):
    """Reproduce only V27 S; reject runs not matching the frozen l27 SHA receipt."""
    if type(expected_sha256) is not str or re.fullmatch(r"[a-f0-9]{64}", expected_sha256) is None:
        raise ValueError("expected_sha256 must be the frozen lowercase SHA-256 receipt")
    a = _input(W)
    blob = _LEGACY_HEADER + b"".join(_v27._scalar_fit(tile) for tile in _v27._tiles(a))
    if len(blob) != FULL_BYTES:
        raise RuntimeError("V27 full scalar artifact no longer matches V28.0 full budget")
    actual = hashlib.sha256(blob).hexdigest()
    if not hmac.compare_digest(actual, expected_sha256):
        raise ValueError(f"V27 full scalar SHA mismatch: expected {expected_sha256}, got {actual}")
    return blob


def decode_full(blob):
    """Decode only a canonical V27 scalar control, not a routed V27 artifact."""
    if type(blob) is not bytes or len(blob) != FULL_BYTES or blob[:_HEAD.size] != _LEGACY_HEADER:
        raise ValueError("bad V27 full scalar matrix header or byte length")
    out = np.empty(SHAPE, dtype=np.float32)
    offset = _HEAD.size
    for i in range(len(TILE_BYTES)):
        tile = _v27._scalar_dense(blob[offset:offset+_v27._RECORD])
        _v27._untile(out, i, tile)
        offset += _v27._RECORD
    return out
