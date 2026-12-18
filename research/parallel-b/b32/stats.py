"""B3.2 independent paired-block statistics; no fixture/encoder dependencies."""

from __future__ import annotations

import math
from numbers import Integral, Real
from statistics import NormalDist

import numpy as np


OLD_FAMILIES = ("S", "C", "M", "N")
PRIMARY_FAMILIES = ("SC75", "SC25", "SN50", "CN50")
FAMILIES = OLD_FAMILIES + PRIMARY_FAMILIES
SELECTABLE = ("b4", "rvq", "sign")  # also exact EW tie order
COMPARATORS = SELECTABLE + ("pq",)
METHODS = COMPARATORS + ("adaptive",)
METRICS = ("EW", "EX")
PRIMARY_BLOCKS = 48
CALIBRATION_BLOCKS = 4
BOOTSTRAP_RESAMPLES = 50_000
BOOTSTRAP_SEED = 0xB3204808  # separate from B4.1/B3.1
BOOTSTRAP_CHUNK = 192
CI_LEVEL = 0.9875
CI_PROBS = (0.00625, 0.99375)
EX_TARGET = -0.010
MEAN_REGRET_MAX = 0.0025
P95_REGRET_MAX = 0.010
MIN_SELECTED = 2
FORECAST_Z = NormalDist().inv_cdf(CI_PROBS[1])
HALFWIDTH_GUIDE = 0.010


def _number(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name}: numeric metric required")
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name}: expected finite nonnegative metric")
    return value


def _require_finite(a):
    if not np.isfinite(a).all():
        raise ValueError("nonfinite statistics")


def _checked_rows(rows, n):
    if not isinstance(rows, (list, tuple)) or len(rows) != n * len(FAMILIES):
        raise ValueError(f"expected exactly {n} matched blocks × {len(FAMILIES)} families")
    blocks = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("each block row must be a dict")
        block, family = row.get("block"), row.get("family")
        if isinstance(block, (bool, np.bool_)) or not isinstance(block, Integral):
            raise ValueError("block ID must be an integer")
        if not isinstance(family, str) or family not in FAMILIES:
            raise ValueError("unknown or missing family")
        members = blocks.setdefault(int(block), {})
        if family in members:
            raise ValueError(f"duplicate block/family: {block}/{family}")
        encoded = []
        prefix = f"{block}/{family}"
        for method in METHODS:
            fields = row.get(method)
            if not isinstance(fields, dict):
                raise ValueError(f"{prefix}: missing {method} metrics")
            encoded.append([_number(fields.get(m), f"{prefix}/{method}/{m}") for m in METRICS])
        selected = row.get("selected")
        # min returns the first matching item for equal numeric keys; no epsilon.
        best = min(range(len(SELECTABLE)), key=lambda i: encoded[i][0])
        if selected != SELECTABLE[best]:
            raise ValueError(f"{prefix}: selected codec disagrees with exact EW argmin/tie order")
        if encoded[-1] != encoded[best]:
            raise ValueError(f"{prefix}: adaptive metrics do not exactly match the selected record")
        members[family] = (encoded, best)
    if len(blocks) != n or any(set(members) != set(FAMILIES) for members in blocks.values()):
        raise ValueError(f"every one of {n} unique blocks must contain all 8 families exactly once")
    ids = sorted(blocks)
    # [block, family, method, metric]
    scores = np.asarray([[blocks[b][f][0] for f in FAMILIES] for b in ids], dtype=np.float64)
    chosen = np.asarray([[blocks[b][f][1] for f in FAMILIES] for b in ids], dtype=np.int64)
    return scores, chosen


def _bootstrap(deltas):
    n, families, rivals, metrics = deltas.shape
    sample = np.empty((BOOTSTRAP_RESAMPLES, families + 2, rivals, metrics), dtype=np.float64)
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    cutoff = len(OLD_FAMILIES)
    for start in range(0, BOOTSTRAP_RESAMPLES, BOOTSTRAP_CHUNK):
        stop = min(start + BOOTSTRAP_CHUNK, BOOTSTRAP_RESAMPLES)
        # One shared draw carries all families, four comparators and both metrics.
        indices = rng.integers(n, size=(stop-start, n), dtype=np.int64)
        means = deltas[indices].mean(axis=1)
        sample[start:stop, :families] = means
        sample[start:stop, families] = means[:, cutoff:].mean(axis=1)
        sample[start:stop, families+1] = means[:, :cutoff].mean(axis=1)
    _require_finite(sample)
    ci = np.quantile(sample, CI_PROBS, axis=0, method="linear")
    _require_finite(ci)
    if np.any(ci[0] > ci[1]):
        raise ValueError("inverted confidence interval")
    return ci


def _freq(chosen):
    counts = {method: int(np.count_nonzero(chosen == i)) for i, method in enumerate(SELECTABLE)}
    return {"counts": counts, "fractions": {method: count / chosen.size for method, count in counts.items()},
            "formats_used": sum(count > 0 for count in counts.values()), "rows": int(chosen.size)}


def _regret(scores):
    adversary = np.min(scores[..., :len(SELECTABLE), 1], axis=-1)
    gaps = scores[..., -1, 1] - adversary
    _require_finite(gaps)
    if np.any(gaps < 0):
        raise ValueError("adaptive EX better than its own available-codec oracle")
    quantiles = np.quantile(gaps, (0.50, 0.95), method="linear")
    values = np.asarray((gaps.mean(), quantiles[0], quantiles[1], gaps.max()))
    _require_finite(values)
    return {
        "definition": "adaptive EX minus min EX of B4, RVQ, SIGN in the same row; excludes PQ",
        "mean": float(values[0]), "p50": float(values[1]), "p95": float(values[2]), "max": float(values[3]),
        "zero_rows": int(np.count_nonzero(gaps == 0)), "rows": int(gaps.size),
        "quantile_method": "linear",
    }


def _metric_winners(scores):
    flat = scores.reshape(-1, len(METHODS), len(METRICS))
    out = {}
    for mi, metric in enumerate(METRICS):
        standing = flat[:, :, mi]
        # All five methods are shown including ties; ADAPTIVE duplicates one source by design.
        winners = standing == standing.min(axis=1, keepdims=True)
        methods = {method: int(winners[:, i].sum()) for i, method in enumerate(METHODS)}
        fixed_values = standing[:, :len(COMPARATORS)]
        fixed = fixed_values == fixed_values.min(axis=1, keepdims=True)
        out[metric] = {
            "all_methods_including_ties": methods,
            "all_method_tied_rows": int(np.count_nonzero(winners.sum(axis=1) > 1)),
            "fixed_methods_including_ties": {method: int(fixed[:, i].sum())
                                             for i, method in enumerate(COMPARATORS)},
            "fixed_method_tied_rows": int(np.count_nonzero(fixed.sum(axis=1) > 1)),
            "mean_winners_including_ties": [method for method, value in zip(METHODS, standing.mean(axis=0), strict=True)
                                            if value == standing.mean(axis=0).min()],
        }
    return out


def _cell(scores, chosen, contrasts, ci, pos):
    means = scores.reshape(-1, len(METHODS), len(METRICS)).mean(axis=0)
    _require_finite(means)
    return {
        "means": {
            method: {key: float(means[i, j]) for j, key in enumerate(METRICS)}
            for i, method in enumerate(METHODS)
        },
        "adaptive_minus": {
            rival: {metric: {"delta": float(contrasts[ri, mi]), "ci": [float(x) for x in ci[:, pos, ri, mi]]}
                    for mi, metric in enumerate(METRICS)}
            for ri, rival in enumerate(COMPARATORS)
        },
        "regret": _regret(scores),
        "selection": _freq(chosen),
        "metric_winners": _metric_winners(scores),
    }


def summarize(rows):
    """Fixed primary transition families; old families descriptive and separate."""
    scores, chosen = _checked_rows(rows, PRIMARY_BLOCKS)
    deltas = scores[..., -1:, :] - scores[..., :len(COMPARATORS), :]
    contrasts = deltas.mean(axis=0)
    _require_finite(contrasts)
    ci = _bootstrap(deltas)
    by_family = {
        f: _cell(scores[:, fi], chosen[:, fi], contrasts[fi], ci, fi) for fi, f in enumerate(FAMILIES)
    }
    cutoff = len(OLD_FAMILIES)
    primary = _cell(scores[:, cutoff:], chosen[:, cutoff:], contrasts[cutoff:].mean(axis=0), ci, len(FAMILIES))
    old = _cell(scores[:, :cutoff], chosen[:, :cutoff], contrasts[:cutoff].mean(axis=0), ci, len(FAMILIES)+1)
    superiority = {}
    for rival in COMPARATORS:
        ex = primary["adaptive_minus"][rival]["EX"]
        point = ex["delta"] <= EX_TARGET
        upper = ex["ci"][1] < 0.0
        superiority[rival] = {
            "EX": ex, "point_at_or_below_target": point, "ci_upper_below_zero": upper,
            "qualified_win": point and upper,
        }
    checks = {
        "complete_matched_blocks": True,
        "blocks": PRIMARY_BLOCKS,
        "each_row_exact_EW_argmin_and_tie_verified": True,
        "each_row_adaptive_metrics_identity_verified": True,
        "finite_ordered_intervals": True,
        "all_four_formal_wins": all(row["qualified_win"] for row in superiority.values()),
        "primary_mean_regret_ok": primary["regret"]["mean"] <= MEAN_REGRET_MAX,
        "primary_p95_regret_ok": primary["regret"]["p95"] <= P95_REGRET_MAX,
        "primary_uses_at_least_two_formats": primary["selection"]["formats_used"] >= MIN_SELECTED,
    }
    go = (checks["all_four_formal_wins"] and checks["primary_mean_regret_ok"] and
          checks["primary_p95_regret_ok"] and checks["primary_uses_at_least_two_formats"])
    return {
        "classification": "GO" if go else "NO_GO",
        "go": go,
        "delta_sign": "ADAPTIVE minus named fixed comparator; lower is better",
        "primary_families": list(PRIMARY_FAMILIES),
        "old_families": list(OLD_FAMILIES),
        "primary": primary,
        "old_descriptive": old,
        "family": by_family,
        "formal_EX_wins": superiority,
        "thresholds": {
            "formal_EX_delta": EX_TARGET,
            "primary_mean_regret_max": MEAN_REGRET_MAX,
            "primary_p95_regret_max": P95_REGRET_MAX,
            "primary_minimum_formats_used": MIN_SELECTED,
        },
        "selection_EW_tie_order": list(SELECTABLE),
        "checks": checks,
        "bootstrap": {
            "rng": "PCG64",
            "seed": BOOTSTRAP_SEED,
            "resamples": BOOTSTRAP_RESAMPLES,
            "unit": "one block carrying all 8 families, all comparisons and both metrics",
            "primary_two_sided_ci_level": CI_LEVEL,
            "percentile_probabilities": list(CI_PROBS),
            "quantile_method": "linear",
            "scope": "Formal inference: four EX contrasts across equally weighted transition families; all other intervals are descriptive.",
        },
    }


def precision(rows):
    """Four-block EX precision forecast; never re-powers or changes n=48."""
    scores, _ = _checked_rows(rows, CALIBRATION_BLOCKS)
    primary = scores[:, len(OLD_FAMILIES):, :, 1]
    per_block = (primary[:, :, -1:] - primary[:, :, :len(COMPARATORS)]).mean(axis=1)
    _require_finite(per_block)
    sd = per_block.std(axis=0, ddof=1)
    half = FORECAST_Z * sd / math.sqrt(PRIMARY_BLOCKS)
    _require_finite(half)
    diagnostics = {
        rival: {"sd_of_paired_block_delta": float(sd[i]), "forecast_halfwidth": float(half[i]),
                "sufficient": bool(half[i] <= HALFWIDTH_GUIDE)}
        for i, rival in enumerate(COMPARATORS)
    }
    sufficient = all(row["sufficient"] for row in diagnostics.values())
    return {
        "classification": "PRECISION_OK" if sufficient else "PILOT_ONLY",
        "sufficient_precision": sufficient,
        "calibration_blocks": CALIBRATION_BLOCKS,
        "primary_blocks_fixed": PRIMARY_BLOCKS,
        "primary_families": list(PRIMARY_FAMILIES),
        "metric": "EX",
        "z_two_sided": FORECAST_Z,
        "maximum_halfwidth": HALFWIDTH_GUIDE,
        "versus": diagnostics,
        "scope": "Forecast from four paired blocks; does not change primary n or test outcomes.",
    }
