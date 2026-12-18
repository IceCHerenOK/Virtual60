"""V26.0 independent, exact dense Sylvester/triangular reference.

The intentionally dense construction is limited to the approved small sizes.
It does not share parity logic, a sparse implementation or a fast transform.
"""
from numbers import Integral

import numpy as np


ALLOWED = (4, 8, 16, 32, 64, 128)
MAX_INT64 = (1 << 63) - 1


def _bounds(n: int) -> tuple[int, int]:
    # L[i,j] = max(i+1-j,0); the sum of column j is T_(n-j).
    # In H@L every term is ±L[i,j], so column j's absolute partial sums
    # are bounded by T_(n-j). The next product sums at most all those bounds.
    # Python integer arithmetic here is deliberately done before any dot.
    return n * (n + 1) // 2, n * (n + 1) * (n + 2) // 6


def dense(n: int) -> np.ndarray:
    """Return n×n H @ L @ H.T exactly in signed int64, without normalization."""
    if isinstance(n, bool) or not isinstance(n, Integral) or int(n) not in ALLOWED:
        raise ValueError("dense reference size must be one of 4, 8, 16, 32, 64, 128")
    n = int(n)
    bound1, bound2 = _bounds(n)
    if max(bound1, bound2) > MAX_INT64:
        raise OverflowError("dense matrix multiplication would exceed signed int64")

    H = np.array([[1]], dtype=np.int64)
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    L = np.zeros((n, n), dtype=np.int64)
    for i in range(n):
        L[i, : i + 1] = np.arange(i + 1, 0, -1, dtype=np.int64)

    left = H @ L
    out = left @ H.T
    if not (np.all(left >= -bound1) and np.all(left <= bound1)
            and np.all(out >= -bound2) and np.all(out <= bound2)):
        raise ArithmeticError("computed value breaks the signed integer bound")
    return out
