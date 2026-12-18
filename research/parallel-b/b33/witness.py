"""B3.3 fixed physical-layout witness; deliberately not an experiment fixture."""
from __future__ import annotations

import numpy as np


BLOCKS = 4
ROWS_PER_BLOCK = 256
CODES = 8
ROWS_PER_CODE = 32
PAIRS_PER_CODE = ROWS_PER_CODE // 2
WIDTH = 64
ROWS = BLOCKS * ROWS_PER_BLOCK


def _first_row(block: int, code: int, pair: int) -> int:
    return block * ROWS_PER_BLOCK + code * ROWS_PER_CODE + 2 * pair


def _base_numerators() -> np.ndarray:
    """Fixed eight sign rows; actual values are these integer numerators /16."""
    return np.array([[4 if (code & (col % 8)).bit_count() % 2 == 0 else -4
                      for col in range(WIDTH)] for code in range(CODES)], dtype=np.int16)


def witness() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (W_A, W_C, k, perm), with perm indexed new-row -> old-row.

    Both targets are C-contiguous little-endian binary16. Base IDs are uint8,
    permutation IDs are int64. Within every block, each base has 32 rows.
    """
    k = np.tile(np.repeat(np.arange(CODES, dtype=np.uint8), ROWS_PER_CODE), BLOCKS)
    a = _base_numerators()[k].copy()
    for block in range(BLOCKS):
        for code in range(CODES):
            for pair in range(PAIRS_PER_CODE):
                row = _first_row(block, code, pair)
                axis = 3 * block + pair % 3
                amplitude = pair + 1
                a[row, axis] += amplitude
                a[row + 1, axis] -= amplitude
    w_a = (a.astype(np.float32) / 16).astype("<f2", order="C")

    order = []
    for new_block in range(BLOCKS):
        for code in range(CODES):
            for old_block in range(BLOCKS):
                for pair in range(PAIRS_PER_CODE):
                    if (old_block + pair) % BLOCKS == new_block:
                        old = _first_row(old_block, code, pair)
                        order.extend((old, old + 1))
    perm = np.array(order, dtype=np.int64)
    if not np.array_equal(np.sort(perm), np.arange(ROWS)) or not np.array_equal(k[perm], k):
        raise AssertionError("witness permutation must be bijective within each fixed base code")
    w_c = np.ascontiguousarray(w_a[perm], dtype="<f2")
    return w_a, w_c, k, perm
