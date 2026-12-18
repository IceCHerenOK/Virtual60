"""Compact shared-input B4.0 evaluator, stdlib only. No generator dependency."""
from math import isfinite
from struct import Struct

HEADER = Struct('<4s6H16x').pack(b'B4D0', 1, 1024, 64, 8, 4, 0)
HALF = Struct('<4864e')
FLOAT = Struct('<f')
SIZE = 10784

def encode(D, U, A, k):
    if any(len(matrix) != n or any(len(row) != d for row in matrix)
           for matrix, n, d in ((D,8,64),(U,4,64),(A,1024,4))):
        raise ValueError('bad matrix shape')
    if len(k) != 1024 or any(type(i) is not int or not 0 <= i < 8 for i in k):
        raise ValueError('bad base IDs')
    vals = [v for matrix in (D, U, A) for row in matrix for v in row]
    if not all(map(isfinite, vals)):
        raise ValueError('nonfinite weights')
    return HEADER + HALF.pack(*vals) + bytes(k)

def load(blob):
    if len(blob) != SIZE or blob[:32] != HEADER:
        raise ValueError('bad B4.0 header or size')
    w = HALF.unpack_from(blob, 32)
    k = blob[9760:]
    if max(k) >= 8 or not all(map(isfinite, w)):
        raise ValueError('bad IDs or nonfinite weights')
    return w, k

def f32(v):
    try:
        rounded = FLOAT.unpack(FLOAT.pack(v))[0]
    except (OverflowError, ValueError) as exc:
        raise ValueError('outside the finite binary32 range') from exc
    if not isfinite(rounded):
        raise ValueError('nonfinite binary32 value')
    return rounded

def evaluate(blob, x):
    if len(x) != 64 or not all(type(v) in (float,int) and isfinite(v) for v in x):
        raise ValueError('one shared finite flat vector of length 64 is required')
    w, k = load(blob)
    x = tuple(map(f32, x))
    dots = []
    for off in range(0, 768, 64):
        acc = 0.
        for j, v in enumerate(x):
            acc = f32(acc + f32(w[off+j]*v))
        dots.append(acc)
    out = []
    for g, base in enumerate(k):
        a = 768 + 4*g
        delta = 0.
        for r in range(4):
            delta = f32(delta + f32(w[a+r]*dots[8+r]))
        out.append(f32(dots[base] + delta))
    return out

