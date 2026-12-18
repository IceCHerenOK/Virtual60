"""V24.4 paired, crossed percentile bootstrap. No file I/O or model imports.

All deltas are left minus right. Accuracy uses fractions, not percentages.
Book positions are zero-based, RU 0..7, EN 8..15. Each reported overall
mean gives the two languages equal weight, even after deleting one book.
"""
import numpy as np


ORDERS = (2441, 2442, 2443, 2444)
SCHEMES = (65537, 100003, 127031)
SEED = 2442026
REPS = 50_000
_A = tuple(f"A{i}" for i in ORDERS)
_B = tuple(f"B{i}_{j}" for i in ORDERS for j in SCHEMES)
_KEYS = ("C",) + _A + _B
_PAIRS = ("A-B", "A-C", "B-C")


def _validate(mapping, metric):
    if not isinstance(mapping, dict) or set(mapping) != set(_KEYS):
        raise ValueError(f"{metric} must contain C, four A runs and all twelve B runs")
    data = {}
    for key in _KEYS:
        x = np.asarray(mapping[key])
        if x.shape != (16,) or x.dtype.kind not in "iuf":
            raise ValueError(f"{metric}/{key} must have 16 real book means")
        x = x.astype(np.float64, copy=False)
        if not np.isfinite(x).all() or (x < 0).any() or (metric == "acc" and (x > 1).any()):
            raise ValueError(f"{metric}/{key} contains nonfinite or out-of-range values")
        data[key] = x
    return data


def _means(x):
    ru, en = float(x[:8].mean()), float(x[8:].mean())
    return {"mean": (ru + en) / 2, "ru": ru, "en": en}


def _counts(rng, n):
    # Each row of counts is one bootstrap draw of n items with replacement.
    # Keep integer multiplicities until the final contraction.
    ids = rng.integers(0, n, size=(REPS, n))
    return np.stack([(ids == j).sum(1) for j in range(n)], axis=1).astype(np.uint8)


def _draws():
    rng = np.random.Generator(np.random.PCG64(SEED))
    return tuple(_counts(rng, n) for n in (8, 8, 4, 3))


def _replicates(a, b, c, draws):
    """Return [contrast, overall/RU/EN, repeat] without expanded resamples.

    a[order,book], b[order,scheme,book], c[book]. The same order weights
    apply to A and B. One scheme draw is shared across every selected order.
    No order or scheme multiplicity is applied to the fixed baseline.
    """
    ru, en, orders, schemes = draws
    n = len(orders)
    samples = np.empty((3, 3, n), dtype=np.float64)
    for start in range(0, n, 1024):
        sl = slice(start, start + 1024)
        ow = orders[sl].astype(np.float64) / 4
        sw = schemes[sl].astype(np.float64)
        # Contract over orders, then schemes, without materializing replicated
        # books or a repeat x sampled-order x sampled-scheme x book tensor.
        aa = np.einsum("ni,ik->nk", ow, a)
        by_scheme = np.einsum("ni,ijk->njk", ow, b)
        bb = np.einsum("nj,njk->nk", sw, by_scheme) / 3
        for i, delta in enumerate((aa - bb, aa - c, bb - c)):
            r = np.einsum("ni,ni->n", ru[sl], delta[:, :8]) / 8
            e = np.einsum("ni,ni->n", en[sl], delta[:, 8:]) / 8
            samples[i, 0, sl] = (r + e) / 2
            samples[i, 1, sl] = r
            samples[i, 2, sl] = e
    return samples


def _interval(x, primary=False):
    q = .0125 if primary else .025
    low, high = np.quantile(x, [q, 1-q], method="linear")
    return {"level": .975 if primary else .95, "low": float(low), "high": float(high)}


def _differences(a, b, c):
    am = a.mean(axis=0)
    bm = b.mean(axis=(0, 1))
    return (am-bm, am-c, bm-c)


def _sensitivity(a, b, c, index, by_book):
    # Reweight the remaining seven books only within their own language.
    ru, en = by_book[:8], by_book[8:]
    drop_book = []
    for i in range(16):
        r = np.delete(ru, i) if i < 8 else ru
        e = np.delete(en, i-8) if i >= 8 else en
        drop_book.append(float((r.mean()+e.mean())/2))
    drop_order = {}
    for i, name in enumerate(ORDERS):
        diff = _differences(np.delete(a, i, 0), np.delete(b, i, 0), c)[index]
        drop_order[str(name)] = _means(diff)["mean"]
    # No permutation axis exists in A-C.
    drop_scheme = {}
    if index != 1:
        for j, name in enumerate(SCHEMES):
            diff = _differences(a, np.delete(b, j, 1), c)[index]
            drop_scheme[str(name)] = _means(diff)["mean"]
    return {"book": drop_book, "order": drop_order, "scheme": drop_scheme}


def _metric(data, metric, draws):
    a = np.stack([data[key] for key in _A])
    b = np.stack([data[key] for key in _B]).reshape(4, 3, 16)
    c = data["C"]
    samples = _replicates(a, b, c, draws)
    result = {
        "means": {"A": _means(a.mean(0)), "B": _means(b.mean((0, 1))), "C": _means(c)},
        "runs": {key: _means(data[key]) for key in _KEYS},
        "contrasts": {},
    }
    for i, delta in enumerate(_differences(a, b, c)):
        primary = metric == "bpt" and i < 2
        row = _means(delta)
        row.update(
            ci=_interval(samples[i, 0], primary),
            ru_ci=_interval(samples[i, 1]),
            en_ci=_interval(samples[i, 2]),
            by_book=delta.tolist(),
            leave_one_out=_sensitivity(a, b, c, i, delta),
        )
        if primary:
            row["passes"] = bool(row["mean"] <= -.05 and row["ci"]["high"] < 0
                                 and row["ru"] < 0 and row["en"] < 0)
        result["contrasts"][_PAIRS[i]] = row
    return result


def analyze(bpt, acc):
    """Return JSON-native results. Only the two pooled primary BPT tests gate win."""
    data = {"bpt": _validate(bpt, "bpt"), "acc": _validate(acc, "acc")}
    draws = _draws()
    result = {metric: _metric(values, metric, draws) for metric, values in data.items()}
    result["win"] = all(result["bpt"]["contrasts"][key]["passes"] for key in _PAIRS[:2])
    result["design"] = {
        "seed": SEED, "generator": "PCG64", "replicates": REPS,
        "quantile": "linear", "method": "two-sided percentile",
        "orders": list(ORDERS), "schemes": list(SCHEMES),
        "draw_order": ["ru_books", "en_books", "orders", "schemes"],
        "book_order": "0..7 RU, 8..15 EN", "language_weights": [.5, .5],
        "accuracy_unit": "fraction", "direction": "left minus right",
        "baseline_checkpoints": 1,
        "limitation": "C is a single fixed checkpoint. Intervals do not include variation across baseline training runs.",
    }
    return result
