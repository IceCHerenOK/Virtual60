"""B3.1 independent block statistics; no fixture/encoder dependencies."""

from __future__ import annotations

import math
from numbers import Integral, Real

import numpy as np


FAMILIES = ("S", "C", "M", "N")
METRICS = ("EW", "EX", "ER")
METHODS = ("sign", "b4", "rvq")
CONTROLS = METHODS[1:]
PRIMARY_FAMILY = "M"
PRIMARY_METRIC = "EX"
PRIMARY_BLOCKS = 64
CALIBRATION_BLOCKS = 4
BOOTSTRAP_RESAMPLES = 50_000
BOOTSTRAP_SEED = 0xB3106404  # independent of B4.1
BOOTSTRAP_CHUNK = 256
CI_LEVEL = 0.975
CI_PROBS = (0.0125, 0.9875)
TARGET_DELTA = -0.010
FORECAST_Z = 2.2414
HALFWIDTH_CEILING = 0.010
GAUSSIAN_N_EW_GUIDE = 0.181690


def _number(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name}: numeric metric required")
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name}: expected finite nonnegative metric")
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
        encoded = []
        for method in METHODS:
            fields = row.get(method)
            if not isinstance(fields, dict):
                raise ValueError(f"{block}/{family}: missing {method} metrics")
            encoded.append([_number(fields.get(m), f"{block}/{family}/{method}/{m}") for m in METRICS])
        members[family] = encoded
    if len(blocks) != n or any(set(members) != set(FAMILIES) for members in blocks.values()):
        raise ValueError(f"every one of {n} unique blocks must contain S,C,M,N exactly once")
    ids = sorted(blocks)
    # [block, family, method, metric]
    return np.asarray([[blocks[b][f] for f in FAMILIES] for b in ids], dtype=np.float64)


def _require_finite(a):
    if not np.isfinite(a).all():
        raise ValueError("nonfinite statistics")


def _bootstrap(deltas):
    n, families, controls, metrics = deltas.shape
    sample = np.empty((BOOTSTRAP_RESAMPLES, families + 1, controls, metrics), dtype=np.float64)
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    for start in range(0, BOOTSTRAP_RESAMPLES, BOOTSTRAP_CHUNK):
        stop = min(start + BOOTSTRAP_CHUNK, BOOTSTRAP_RESAMPLES)
        # One draw moves all families, both contrasts and all metrics in sync.
        indices = rng.integers(n, size=(stop-start, n), dtype=np.int64)
        means = deltas[indices].mean(axis=1)
        sample[start:stop, :families] = means
        sample[start:stop, families] = means.mean(axis=1)
    _require_finite(sample)
    intervals = np.quantile(sample, CI_PROBS, axis=0, method="linear")
    _require_finite(intervals)
    if np.any(intervals[0] > intervals[1]):
        raise ValueError("inverted confidence interval")
    return intervals


def _summary_cell(mean, contrast, ci, pos):
    return {
        "means": {
            method: {key: float(mean[mi, ki]) for ki, key in enumerate(METRICS)}
            for mi, method in enumerate(METHODS)
        },
        "sign_minus": {
            ctrl: {
                metric: {
                    "delta": float(contrast[ci_i, mi]),
                    "ci": [float(x) for x in ci[:, pos, ci_i, mi]],
                } for mi, metric in enumerate(METRICS)
            } for ci_i, ctrl in enumerate(CONTROLS)
        },
    }


def summarize(rows):
    """Fixed primary M-family EX and descriptive family/mixed comparisons."""
    scores = _checked_rows(rows, PRIMARY_BLOCKS)
    deltas = scores[:, :, :1, :] - scores[:, :, 1:, :]
    means, contrasts = scores.mean(axis=0), deltas.mean(axis=0)
    _require_finite(means)
    _require_finite(contrasts)
    ci = _bootstrap(deltas)
    by_family = {
        f: _summary_cell(means[fi], contrasts[fi], ci, fi) for fi, f in enumerate(FAMILIES)
    }
    mixed = _summary_cell(means.mean(axis=0), contrasts.mean(axis=0), ci, len(FAMILIES))
    m = by_family[PRIMARY_FAMILY]["sign_minus"]
    n = by_family["N"]["sign_minus"]
    against = {}
    n_descriptive = {}
    for control in CONTROLS:
        ex = m[control]["EX"]
        ew = m[control]["EW"]
        threshold = ex["delta"] <= TARGET_DELTA
        upper = ex["ci"][1] < 0.0
        direction = ew["delta"] < 0.0
        against[control] = {
            "EX": ex,
            "EW_direction_delta": ew["delta"],
            "EX_point_at_or_below_threshold": threshold,
            "EX_ci_upper_below_zero": upper,
            "EW_point_below_zero": direction,
            "qualified_win": threshold and upper and direction,
        }
        n_descriptive[control] = {
            "EW_point_better": n[control]["EW"]["delta"] < 0.0,
            "EX_point_better": n[control]["EX"]["delta"] < 0.0,
        }
    m_win = all(row["qualified_win"] for row in against.values())
    n_win = all(all(row.values()) for row in n_descriptive.values())
    if m_win:
        classification = "M_AND_N" if n_win else "M_ONLY"
    else:
        classification = "N_ONLY" if n_win else "NO_ADVANTAGE"
    return {
        "classification": classification,
        "go": m_win,
        "delta_sign": "SIGN minus named control; lower is better",
        "primary_M": {
            "inference_metric": "EX",
            "secondary_direction_metric": "EW",
            "EX_point_delta_threshold": TARGET_DELTA,
            "vs": against,
            "formal_win_vs_both": m_win,
        },
        "descriptive_N": {
            "versus": n_descriptive,
            "point_win_on_EW_and_EX_vs_both": n_win,
            "not_a_primary_test": True,
        },
        "gaussian_N_guide": {
            "approximate_EW_guide": GAUSSIAN_N_EW_GUIDE,
            "formula_for_ideal_half_energy_Gaussian_residual": "0.5 * (1 - 2/pi)",
            "observed_N_sign_EW": by_family["N"]["means"]["sign"]["EW"],
            "observed_minus_guide": by_family["N"]["means"]["sign"]["EW"] - GAUSSIAN_N_EW_GUIDE,
            "not_a_gate": True,
        },
        "family": by_family,
        "mixed": mixed,
        "mixed_secondary_not_a_gate": True,
        "checks": {
            "independent_block_count": PRIMARY_BLOCKS,
            "rows_per_family": {f: PRIMARY_BLOCKS for f in FAMILIES},
            "complete_matched_blocks": True,
            "mixed_equal_family_weight": 0.25,
            "finite_ordered_intervals": True,
        },
        "bootstrap": {
            "rng": "PCG64",
            "seed": BOOTSTRAP_SEED,
            "resamples": BOOTSTRAP_RESAMPLES,
            "unit": "one block carrying all four families, both contrasts and all metrics",
            "two_sided_ci_level": CI_LEVEL,
            "percentile_probabilities": list(CI_PROBS),
            "quantile_method": "linear",
            "primary_CIs": "two marginal 97.5% EX intervals for the prespecified M contrasts",
            "other_intervals": "descriptive only, no additional confirmatory inference",
        },
    }


def precision(rows):
    """Four-block forecast, not an outcome test; primary n remains immutable."""
    scores = _checked_rows(rows, CALIBRATION_BLOCKS)
    mi = METRICS.index(PRIMARY_METRIC)
    m = scores[:, FAMILIES.index(PRIMARY_FAMILY), :, mi]
    delta = m[:, :1] - m[:, 1:]
    sd = delta.std(axis=0, ddof=1)
    half = FORECAST_Z * sd / math.sqrt(PRIMARY_BLOCKS)
    _require_finite(half)
    diagnostics = {
        control: {
            "sd_of_paired_block_delta": float(sd[i]),
            "forecast_halfwidth": float(half[i]),
            "sufficient": bool(half[i] <= HALFWIDTH_CEILING),
        }
        for i, control in enumerate(CONTROLS)
    }
    sufficient = all(row["sufficient"] for row in diagnostics.values())
    return {
        "classification": "PRECISION_OK" if sufficient else "PILOT_ONLY",
        "sufficient_precision": sufficient,
        "calibration_blocks": CALIBRATION_BLOCKS,
        "primary_blocks_fixed": PRIMARY_BLOCKS,
        "family": PRIMARY_FAMILY,
        "metric": PRIMARY_METRIC,
        "z_two_sided": FORECAST_Z,
        "maximum_halfwidth": HALFWIDTH_CEILING,
        "versus": diagnostics,
        "scope": "Forecast from four paired blocks; does not change primary n or test outcomes.",
    }
