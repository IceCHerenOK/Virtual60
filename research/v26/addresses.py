"""V26.0 value-independent ordered square-matrix address samples."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator


ALGORITHM = "virtual60-v260-addresses-v1"
SEED_SALT = b"virtual60/v260/address-sampling/v1"
BUCKETS = (
    "endpoint",
    "first_last_row",
    "diagonal",
    "power_neighbor_diagonal",
    "power_crossing",
    "popcount_pair",
    "uniform_random",
)


def _validate(n: int, count: int) -> None:
    if type(n) is not int or not 1 <= n < 2**64:
        raise ValueError("n must be a positive uint64 matrix dimension")
    if type(count) is not int or not 0 <= count <= n * n:
        raise ValueError("count must be a nonnegative integer at most n*n")


def _curated(n: int) -> Iterator[tuple[int, int, str]]:
    last = n - 1
    yield 0, 0, "endpoint"
    yield last, last, "endpoint"
    for row, col in ((0, last), (last, 0), (0, n // 2), (last, n // 2)):
        yield row, col, "first_last_row"
    for i in (n // 3, 2 * n // 3):
        yield i, i, "diagonal"

    p = 1
    while p < n:
        for i in (p - 1, p, p + 1):
            if i < n:
                yield i, i, "power_neighbor_diagonal"
        p <<= 1
    p = 1
    while p < n:
        yield p - 1, p, "power_crossing"
        if p + 1 < n:
            yield p, p + 1, "power_crossing"
        p <<= 1

    bits = last.bit_length()
    for weight in range(1, bits):
        low = (1 << weight) - 1
        high = low << (bits - weight)
        while high >= n:
            high >>= 1
        yield low, high, "popcount_pair"


def _seed(n: int) -> bytes:
    return hashlib.sha256(SEED_SALT + n.to_bytes(8, "little")).digest()


def _random_pairs(n: int) -> Iterator[tuple[int, int]]:
    seed = _seed(n)
    modulus = n * n
    # Reject the incomplete final interval rather than bias modulo reduction.
    limit = (1 << 256) - ((1 << 256) % modulus)
    counter = 0
    while True:
        digest = hashlib.sha256(seed + counter.to_bytes(16, "little")).digest()
        counter += 1
        raw = int.from_bytes(digest, "big")
        if raw < limit:
            yield divmod(raw % modulus, n)


def address_records(n: int, count: int) -> list[tuple[int, int, str]]:
    """Ordered address/bucket records; an earlier bucket wins deduplication."""
    _validate(n, count)
    if count == 0:
        return []
    # Official requests get at least half pseudouniform addresses. Tiny toy
    # requests may spend the first two slots on the mandatory endpoints.
    cap = min(count, max(2, count // 2))
    records = []
    seen = set()  # Membership only, never iteration.
    for row, col, bucket in _curated(n):
        if len(records) == cap:
            break
        pair = row, col
        if pair not in seen:
            seen.add(pair)
            records.append((row, col, bucket))
    if len(records) < count:
        for pair in _random_pairs(n):
            if pair not in seen:
                seen.add(pair)
                records.append((*pair, "uniform_random"))
                if len(records) == count:
                    break
    return records


def addresses(n: int, count: int) -> list[tuple[int, int]]:
    """Return unique zero-based (row, column) pairs in protocol order."""
    return [(row, col) for row, col, _ in address_records(n, count)]


def address_metadata(n: int, count: int) -> dict:
    """JSON-ready provenance only; hash covers the deterministic ordered sample."""
    records = address_records(n, count)
    sample_hash = hashlib.sha256()
    bucket_counts = {bucket: 0 for bucket in BUCKETS}
    popcount_rows = [0] * ((n - 1).bit_length() + 1)
    popcount_cols = [0] * len(popcount_rows)
    for row, col, bucket in records:
        sample_hash.update(row.to_bytes(8, "little") + col.to_bytes(8, "little"))
        bucket_counts[bucket] += 1
        popcount_rows[row.bit_count()] += 1
        popcount_cols[col.bit_count()] += 1
    return {
        "algorithm": ALGORITHM,
        "n": n,
        "count": count,
        "value_independent": True,
        "coordinates": "zero-based row, column",
        "seed_salt_ascii": SEED_SALT.decode("ascii"),
        "seed_derivation": "SHA256(seed_salt_ascii || uint64le(n))",
        "seed_sha256": _seed(n).hex(),
        "random_algorithm": (
            "SHA256(seed || uint128le(counter)), counter starts at 0; read digest as "
            "uint256be, reject raw >= 2^256 - (2^256 mod n^2), divmod(raw mod n^2,n); "
            "skip duplicates and curated pairs"
        ),
        "curated_cap": min(count, max(2, count // 2)),
        "bucket_order": list(BUCKETS),
        "bucket_counts": bucket_counts,
        "row_popcount_counts": popcount_rows,
        "column_popcount_counts": popcount_cols,
        "pairs_sha256": sample_hash.hexdigest(),
        "pairs_hash_encoding": "concatenated uint64le(row), uint64le(column); protocol order",
    }

