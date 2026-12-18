"""V24.5 paired, crossed percentile bootstrap. No file I/O or model imports.

All deltas are left minus right. Accuracy uses fractions, not percentages.
Book positions are zero-based, RU 0..7, EN 8..15. Each reported overall
mean gives the two languages equal weight, even after deleting one book.
"""
import numpy as np


ORDERS = (2451, 2452, 2453, 2454)
SCHEMES = R_SEEDS = (24501, 24502, 24503)
SEED = 2452026
REPS = 50_000
KEYS = ("C",) + tuple(f"{arm}{i}" for arm in "GWJ" for i in ORDERS) + tuple(
    f"R{i}_{j}" for i in ORDERS for j in SCHEMES)
PRIMARY = ("G-W", "G-R")
PAIRS = PRIMARY + ("G-C", "W-C", "R-C", "J-C", "J-W", "J-R", "J-G")


def _validate(mapping, metric):
    if not isinstance(mapping, dict) or set(mapping) != set(KEYS):
        raise ValueError(f"{metric} must contain C, four runs each of G/W/J and all twelve R runs")
    data = {}
    for key in KEYS:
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


def _groups(data):
    groups = {arm: np.stack([data[f"{arm}{i}"] for i in ORDERS]) for arm in "GWJ"}
    groups["R"] = np.stack([[data[f"R{i}_{j}"] for j in SCHEMES] for i in ORDERS])
    groups["C"] = data["C"]
    return groups


def _replicates(groups, draws):
    """Return [contrast, overall/RU/EN, repeat]. C has only a book axis.
    Each R basis draw is shared across orders, each order draw across arms.
    """
    ru, en, orders, schemes = draws
    n = len(orders)
    samples = np.empty((len(PAIRS), 3, n), dtype=np.float64)
    for start in range(0, n, 1024):
        sl = slice(start, start + 1024)
        ow = orders[sl].astype(np.float64) / 4
        sw = schemes[sl].astype(np.float64)
        # Contract over orders, then schemes, without materializing replicated
        # books or a repeat x sampled-order x sampled-scheme x book tensor.
        means = {arm: np.einsum("ni,ik->nk", ow, groups[arm]) for arm in "GWJ"}
        by_scheme = np.einsum("ni,ijk->njk", ow, groups["R"])
        means["R"] = np.einsum("nj,njk->nk", sw, by_scheme) / 3
        means["C"] = groups["C"]
        for i, (left, _, right) in enumerate(PAIRS):
            delta = means[left] - means[right]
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


def _average(x, order=None, scheme=None):
    if x.ndim == 1:
        return x
    if order is not None:
        x = np.delete(x, order, axis=0)
    if x.ndim == 3 and scheme is not None:
        x = np.delete(x, scheme, axis=1)
    return x.reshape(-1, 16).mean(axis=0)


def _sensitivity(groups, pair, by_book):
    left, _, right = pair

    def omit(**kwargs):
        return _means(_average(groups[left], **kwargs) - _average(groups[right], **kwargs))["mean"]

    # Reweight the remaining seven books only within their own language.
    ru, en = by_book[:8], by_book[8:]
    drop_book = []
    for i in range(16):
        r = np.delete(ru, i) if i < 8 else ru
        e = np.delete(en, i-8) if i >= 8 else en
        drop_book.append(float((r.mean()+e.mean())/2))
    drop_order = {str(name): omit(order=i) for i, name in enumerate(ORDERS)}
    drop_scheme = {str(name): omit(scheme=j) for j, name in enumerate(SCHEMES)} if "R" in pair else {}
    return {"book": drop_book, "order": drop_order, "scheme": drop_scheme}


def _metric(data, metric, draws):
    groups = _groups(data)
    means = {arm: _average(x) for arm, x in groups.items()}
    samples = _replicates(groups, draws)
    result = {
        "means": {arm: _means(x) for arm, x in means.items()},
        "runs": {key: _means(data[key]) for key in KEYS},
        "contrasts": {},
    }
    for i, pair in enumerate(PAIRS):
        delta = means[pair[0]] - means[pair[2]]
        primary = metric == "bpt" and pair in PRIMARY
        row = _means(delta)
        row.update(
            ci=_interval(samples[i, 0], primary),
            ru_ci=_interval(samples[i, 1]),
            en_ci=_interval(samples[i, 2]),
            by_book=delta.tolist(),
            leave_one_out=_sensitivity(groups, pair, delta),
        )
        if primary:
            row["passes"] = bool(row["mean"] <= -.01 and row["ci"]["high"] < 0
                                 and row["ru"] < 0 and row["en"] < 0)
        result["contrasts"][pair] = row
    return result


def analyze(bpt, acc):
    """Return JSON-native results. Only the two pooled primary BPT tests gate win."""
    data = {"bpt": _validate(bpt, "bpt"), "acc": _validate(acc, "acc")}
    draws = _draws()
    result = {metric: _metric(values, metric, draws) for metric, values in data.items()}
    result["win"] = all(result["bpt"]["contrasts"][key]["passes"] for key in PRIMARY)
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
