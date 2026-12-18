"""B4.1 preregistered paired block statistics; no fixture/model dependency."""

from __future__ import annotations

import math
from numbers import Integral, Real

import numpy as np


FAMILIES = ("S", "C", "M", "N")
METRICS = ("EW", "EX", "ER")
PRIMARY_METRICS = METRICS[:2]
METHODS = ("b4", "rvq")
PRIMARY_BLOCKS = 64
CALIBRATION_BLOCKS = 8
BOOTSTRAP_RESAMPLES = 50_000
BOOTSTRAP_SEED = 0xB4106404
BOOTSTRAP_CHUNK = 256
QUANTILES = (0.0125, 0.9875)
CI_LEVEL = 0.975
TARGET_DELTA = -0.010
LOWER_EPSILON = 1e-12
FORECAST_Z = 2.2414
FORECAST_MAX_HALFWIDTH = 0.010


def _number(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name}: numeric value required")
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name}: expected finite nonnegative value")
    return value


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
        metrics = []
        prefix = f"{block}/{family}"
        for method in METHODS:
            fields = row.get(method)
            if not isinstance(fields, dict):
                raise ValueError(f"{prefix}: missing {method} metrics")
            metrics.append([_number(fields.get(m), f"{prefix}/{method}/{m}") for m in METRICS])
        members[family] = (metrics, _number(row.get("lower"), f"{prefix}/lower"))
    if len(blocks) != n or any(set(members) != set(FAMILIES) for members in blocks.values()):
        raise ValueError(f"every one of {n} unique block IDs must contain S,C,M,N exactly once")
    block_ids = sorted(blocks)
    scores = np.asarray([[blocks[b][f][0] for f in FAMILIES] for b in block_ids], dtype=np.float64)
    lower = np.asarray([[blocks[b][f][1] for f in FAMILIES] for b in block_ids], dtype=np.float64)
    return block_ids, scores, lower


def _finite(a):
    if not np.isfinite(a).all():
        raise ValueError("nonfinite statistics")


def _bootstrap(deltas):
    n, families, metrics = deltas.shape
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    sample = np.empty((BOOTSTRAP_RESAMPLES, families + 1, metrics), dtype=np.float64)
    for start in range(0, BOOTSTRAP_RESAMPLES, BOOTSTRAP_CHUNK):
        stop = min(start + BOOTSTRAP_CHUNK, BOOTSTRAP_RESAMPLES)
        # One block draw carries all four family results and all metrics together.
        indices = rng.integers(n, size=(stop-start, n), dtype=np.int64)
        family_means = deltas[indices].mean(axis=1)
        sample[start:stop, :families, :] = family_means
        sample[start:stop, families, :] = family_means.mean(axis=1)
    _finite(sample)
    cis = np.quantile(sample, QUANTILES, axis=0, method="linear")
    _finite(cis)
    if np.any(cis[0] > cis[1]):
        raise ValueError("inverted confidence interval")
    return cis


def _point_table(scores, deltas, cis, position):
    points = {}
    for mi, metric in enumerate(METRICS):
        points[metric] = {
            "b4": float(scores[0, mi]),
            "rvq": float(scores[1, mi]),
            "delta": float(deltas[mi]),
            "ci": [float(x) for x in cis[:, position, mi]],
            "primary": metric in PRIMARY_METRICS,
        }
    return points


def _combined_lower(lower, gaps, rows_rvq, rows_b4):
    lower_mean = lower.mean()
    b4_gap, rvq_gap = gaps[..., 0].mean(), gaps[..., 1].mean()
    _finite(np.asarray((lower_mean, b4_gap, rvq_gap)))
    return {
        "vecreal_EW_lower_mean": float(lower_mean),
        "b4_EW_minus_lower_mean": float(b4_gap),
        "rvq_EW_minus_lower_mean": float(rvq_gap),
        "rvq_below_lower_rows": len(rows_rvq),
        "b4_below_lower_rows": len(rows_b4),
        "rvq_mean_below_lower": bool(rvq_gap < -LOWER_EPSILON),
    }


def _lower_table(ids, scores, lower):
    gaps = scores[..., 0] - lower[..., None]
    _finite(gaps)
    b4_rows = []
    rvq_rows = []
    for bi, block in enumerate(ids):
        for fi, family in enumerate(FAMILIES):
            for method, dest in enumerate((b4_rows, rvq_rows)):
                if gaps[bi, fi, method] < -LOWER_EPSILON:
                    dest.append({"block": block, "family": family, "gap": float(gaps[bi, fi, method])})
    families = {
        f: _combined_lower(
            lower[:, fi], gaps[:, fi],
            [r for r in rvq_rows if r["family"] == f],
            [r for r in b4_rows if r["family"] == f],
        ) for fi, f in enumerate(FAMILIES)
    }
    return {
        "metric": "EW",
        "absolute_epsilon": LOWER_EPSILON,
        "b4_satisfies_lower": not b4_rows,
        "b4_below_lower_rows": b4_rows,
        "rvq_below_lower_rows": rvq_rows,
        "family": families,
        "mixed": _combined_lower(lower, gaps, rvq_rows, b4_rows),
        "scope": "A lower bound for real B4, not a lower bound for RVQ.",
    }


def summarize(block_rows):
    """Primary acceptance: exactly 64 complete shared block IDs."""
    ids, scores, lower = _checked_rows(block_rows, PRIMARY_BLOCKS)
    deltas = scores[:, :, 0, :] - scores[:, :, 1, :]
    score_means, delta_means = scores.mean(axis=0), deltas.mean(axis=0)
    _finite(delta_means)
    _finite(score_means)
    cis = _bootstrap(deltas)
    families = {
        f: _point_table(score_means[fi], delta_means[fi], cis, fi)
        for fi, f in enumerate(FAMILIES)
    }
    mixed = _point_table(score_means.mean(axis=0), delta_means.mean(axis=0), cis, len(FAMILIES))
    bounds = _lower_table(ids, scores, lower)
    checks = {
        "primary_block_count": len(ids),
        "rows_per_family": {f: len(ids) for f in FAMILIES},
        "complete_matched_blocks": True,
        "equal_family_weight": 0.25,
        "finite_ordered_intervals": True,
        "threshold_both": {m: mixed[m]["delta"] <= TARGET_DELTA for m in PRIMARY_METRICS},
        "upper_below_zero_both": {m: mixed[m]["ci"][1] < 0.0 for m in PRIMARY_METRICS},
        "M_point_below_zero_both": {m: families["M"][m]["delta"] < 0.0 for m in PRIMARY_METRICS},
        "S_point_below_zero_both": {m: families["S"][m]["delta"] < 0.0 for m in PRIMARY_METRICS},
        "B4_respects_vecreal_EW_lower": bounds["b4_satisfies_lower"],
    }
    go = (all(checks["threshold_both"].values()) and all(checks["upper_below_zero_both"].values())
          and all(checks["M_point_below_zero_both"].values()) and bounds["b4_satisfies_lower"])
    if not bounds["b4_satisfies_lower"]:
        classification = "INVALID_LOWER_BOUND"
    elif go:
        classification = "GO"
    elif all(checks["M_point_below_zero_both"].values()):
        classification = "M_HYPOTHESIS_ONLY"
    elif all(checks["S_point_below_zero_both"].values()):
        classification = "S_ONLY_SUPPORTIVE"
    else:
        classification = "NO_GENERAL_ADVANTAGE"
    c_rvq_better = {m: families["C"][m]["delta"] > 0.0 for m in PRIMARY_METRICS}
    return {
        "classification": classification,
        "go": go,
        "delta_sign": "B4 minus RVQ; lower is better",
        "mixed_point_threshold": TARGET_DELTA,
        "family": families,
        "mixed": mixed,
        "vecreal_lower": bounds,
        "ordinary_specialization_C": {
            "rvq_point_better": c_rvq_better,
            "rvq_point_better_both": all(c_rvq_better.values()),
            "rvq_secondary_ci_lower_above_zero": {
                m: families["C"][m]["ci"][0] > 0.0 for m in PRIMARY_METRICS
            },
            "scope": "Descriptive per-family result; not an additional primary test.",
        },
        "checks": checks,
        "bootstrap": {
            "rng": "PCG64",
            "seed": BOOTSTRAP_SEED,
            "resamples": BOOTSTRAP_RESAMPLES,
            "unit": "one matched block carrying all four families and metrics",
            "ci_level_two_sided": CI_LEVEL,
            "percentile_probabilities": list(QUANTILES),
            "quantile_method": "linear",
        },
    }


def precision(rows):
    """Calibration forecast, not an outcome test; primary n remains fixed."""
    ids, scores, lower = _checked_rows(rows, CALIBRATION_BLOCKS)
    # First average the four equally weighted family deltas inside each block.
    matched = (scores[:, :, 0, :] - scores[:, :, 1, :]).mean(axis=1)
    _finite(matched)
    sd = matched.std(axis=0, ddof=1)
    half = FORECAST_Z * sd / math.sqrt(PRIMARY_BLOCKS)
    _finite(half)
    diagnostics = {
        m: {"sd_of_matched_block_delta": float(sd[i]), "forecast_halfwidth": float(half[i]),
            "sufficient": bool(half[i] <= FORECAST_MAX_HALFWIDTH)}
        for i, m in enumerate(PRIMARY_METRICS)
    }
    lower_valid = _lower_table(ids, scores, lower)["b4_satisfies_lower"]
    sufficient = all(row["sufficient"] for row in diagnostics.values())
    return {
        "calibration_blocks": CALIBRATION_BLOCKS,
        "primary_blocks_fixed": PRIMARY_BLOCKS,
        "z_two_sided": FORECAST_Z,
        "maximum_halfwidth": FORECAST_MAX_HALFWIDTH,
        "metrics": diagnostics,
        "B4_respects_vecreal_EW_lower": lower_valid,
        "sufficient_precision": sufficient,
        "classification": ("INVALID_LOWER_BOUND" if not lower_valid else
                           "PRECISION_OK" if sufficient else "PILOT_ONLY"),
        "scope": "Forecast from eight paired blocks; does not change primary n or test outcomes.",
    }
