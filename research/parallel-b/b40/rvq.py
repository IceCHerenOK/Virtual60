"""B4.0: fixed residual vector-quantized table and compact FP32 evaluator.

Wire order: one 32-byte header, eight 64-value binary16 base rows,
sixty 64-value binary16 residual rows, 1024 base IDs, 1024 residual IDs.
Projection is dot(base, x) + dot(residual, x), not a dot of expanded rows.
"""
from math import isfinite
from numbers import Integral, Real
from struct import Struct


ROWS = 1024
WIDTH = 64
BASE_ROWS = 8
RESIDUAL_ROWS = 60
HEADER = Struct("<4s6H16x").pack(b"RVQ0", 1, ROWS, WIDTH, BASE_ROWS, RESIDUAL_ROWS, 0)
HALF_ROW = Struct("<64e")
SINGLE = Struct("<f")

BASE_AT = len(HEADER)
RESIDUAL_AT = BASE_AT + BASE_ROWS * HALF_ROW.size
BASE_IDS_AT = RESIDUAL_AT + RESIDUAL_ROWS * HALF_ROW.size
RESIDUAL_IDS_AT = BASE_IDS_AT + ROWS
SIZE = RESIDUAL_IDS_AT + ROWS


def f32(value: float) -> float:
    """Round one operation to finite IEEE binary32 (no fused operations)."""
    try:
        rounded = SINGLE.unpack(SINGLE.pack(value))[0]
    except (OverflowError, ValueError) as exc:
        raise ValueError("outside the finite binary32 range") from exc
    if not isfinite(rounded):
        raise ValueError("nonfinite binary32 value")
    return rounded


def _items(values, length: int, name: str, *, byte_sequence: bool = False) -> tuple:
    if isinstance(values, (str, dict, set, frozenset)) or (
        not byte_sequence and isinstance(values, (bytes, bytearray))
    ):
        raise TypeError(f"{name} must be a sequence")
    try:
        size = len(values)
    except TypeError as exc:
        raise TypeError(f"{name} must be a finite sequence with known length") from exc
    if size != length:
        raise ValueError(f"{name} must contain exactly {length} entries")
    items = tuple(values)
    if len(items) != length:
        raise ValueError(f"{name} changed size while reading")
    return items


def _finite_real(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must contain real numbers")
    try:
        converted = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} contains a value outside the finite range") from exc
    if not isfinite(converted):
        raise ValueError(f"{name} contains a nonfinite value")
    return converted


def _encode_book(book, count: int, name: str) -> bytes:
    packed = []
    for row in _items(book, count, name):
        values = tuple(_finite_real(item, name) for item in _items(row, WIDTH, name + " row"))
        try:
            packed.append(HALF_ROW.pack(*values))
        except OverflowError as exc:
            raise ValueError(f"{name} contains a value outside the finite binary16 range") from exc
    return b"".join(packed)


def _encode_ids(ids, count: int, name: str) -> bytes:
    items = _items(ids, ROWS, name, byte_sequence=True)
    if any(isinstance(i, bool) or not isinstance(i, Integral) for i in items):
        raise TypeError(f"{name} must contain integer IDs")
    if any(i < 0 or i >= count for i in items):
        raise ValueError(f"{name} contains an out-of-range ID")
    return bytes(int(i) for i in items)


def encode(D, V, k, t) -> bytes:
    """Serialize one RVQ table; no training artifacts or external inputs."""
    base = _encode_book(D, BASE_ROWS, "D")
    residual = _encode_book(V, RESIDUAL_ROWS, "V")
    return HEADER + base + residual + _encode_ids(k, BASE_ROWS, "k") + _encode_ids(t, RESIDUAL_ROWS, "t")


def _dot_book(blob: bytes, start: int, count: int, x: tuple[float, ...]) -> list[float]:
    projected = []
    for i in range(count):
        row = HALF_ROW.unpack_from(blob, start + i * HALF_ROW.size)
        accumulator = 0.0
        for weight, value in zip(row, x):
            if not isfinite(weight):
                raise ValueError("nonfinite binary16 codebook entry")
            accumulator = f32(accumulator + f32(weight * value))
        projected.append(accumulator)
    return projected


def evaluate(blob: bytes, x) -> list[float]:
    """Evaluate one common 64-value input without constructing the 1024x64 table."""
    if type(blob) is not bytes:
        raise TypeError("expected an immutable RVQ bytes blob")
    if len(blob) != SIZE or blob[:BASE_AT] != HEADER:
        raise ValueError("invalid RVQ size or header")
    k = blob[BASE_IDS_AT:RESIDUAL_IDS_AT]
    t = blob[RESIDUAL_IDS_AT:]
    if max(k) >= BASE_ROWS or max(t) >= RESIDUAL_ROWS:
        raise ValueError("invalid RVQ dictionary ID")
    common = tuple(f32(_finite_real(value, "x")) for value in _items(x, WIDTH, "x"))
    base = _dot_book(blob, BASE_AT, BASE_ROWS, common)
    residual = _dot_book(blob, RESIDUAL_AT, RESIDUAL_ROWS, common)
    return [f32(base[i] + residual[j]) for i, j in zip(k, t)]
