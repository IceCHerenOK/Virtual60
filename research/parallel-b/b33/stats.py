"""B3.3 independent paired-block statistics; no fixture/encoder dependencies."""

from __future__ import annotations

import math
from numbers import Integral, Real
from statistics import NormalDist

import numpy as np


CLASSES = ("H1", "H2", "H3", "H4")
PLACEMENTS = ("A", "B", "C")
METHODS = ("global3", "global4", "uniform", "adaptive", "best")
BASELINES = ("global3", "global4", "uniform", "best")
BEST_CANDIDATES = ("global4", "uniform")  # also exact EW tie order
METRICS = ("EW", "EX")
PRIMARY_CONTRASTS = ("delta_A", "interaction")
PRIMARY_BLOCKS = 32
CALIBRATION_BLOCKS = 3
BOOTSTRAP_RESAMPLES = 50_000
BOOTSTRAP_SEED = 0xB330320C  # separate from B4.1/B3.1/B3.2
BOOTSTRAP_CHUNK = 512
CI_LEVEL = 0.975
CI_PROBS = (0.0125, 0.9875)
TARGET_DELTA = -0.010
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
    if not isinstance(rows, (list, tuple)) or len(rows) != n * len(CLASSES) * len(PLACEMENTS):
        raise ValueError(f"expected exactly {n} matched blocks × {len(CLASSES)} classes × {len(PLACEMENTS)} placements")
    keys = {(c,p) for c in CLASSES for p in PLACEMENTS}
    blocks = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("each block row must be a dict")
        block, cls, placement = row.get("block"), row.get("cls"), row.get("placement")
        if isinstance(block, (bool, np.bool_)) or not isinstance(block, Integral):
            raise ValueError("block ID must be an integer")
        if not isinstance(cls,str) or not isinstance(placement,str) or (cls,placement) not in keys:
            raise ValueError("unknown or missing class or placement")
        records = blocks.setdefault(int(block), {})
        if (cls,placement) in records:
            raise ValueError(f"duplicate block/class/placement: {block}/{cls}/{placement}")
        metrics = {}
        prefix = f"{block}/{cls}/{placement}"
        for method in METHODS:
            fields = row.get(method)
            if not isinstance(fields,dict):
                raise ValueError(f"{prefix}: missing {method} metrics")
            metrics[method] = [_number(fields.get(m), f"{prefix}/{method}/{m}") for m in METRICS]
        # Numeric EW argmin with exact global4-before-uniform tie order; neither
        # EX nor global3 is an input. EW and EX come from the same chosen wire.
        chosen = min(BEST_CANDIDATES,key=lambda method:metrics[method][0])
        if metrics["best"] != metrics[chosen]:
            raise ValueError(f"{prefix}: best EW/EX disagree with exact EW-selected {chosen}")
        records[cls,placement] = ([metrics[m] for m in METHODS], BEST_CANDIDATES.index(chosen))
    if len(blocks) != n or any(records.keys() != keys for records in blocks.values()):
        raise ValueError(f"each of {n} unique blocks must contain all 12 class/placement combinations once")
    ids = sorted(blocks)
    # [block, class, placement, method, metric]
    scores = np.asarray([[[blocks[i][c,p][0] for p in PLACEMENTS] for c in CLASSES] for i in ids], dtype=np.float64)
    chosen = np.asarray([[[blocks[i][c,p][1] for p in PLACEMENTS] for c in CLASSES] for i in ids], dtype=np.int64)
    return scores, chosen


def _primary_block_values(scores):
    delta = scores[..., METHODS.index("adaptive"), :] - scores[..., METHODS.index("best"), :]
    # Average the four equally weighted classes within the block, before
    # differencing placements. Match A and C even when marginal variances differ.
    values = delta.mean(axis=1)
    a_ex = values[:,PLACEMENTS.index("A"),METRICS.index("EX")]
    c_ex = values[:,PLACEMENTS.index("C"),METRICS.index("EX")]
    primary = np.column_stack((a_ex,a_ex-c_ex))
    a_ew = values[:,PLACEMENTS.index("A"),METRICS.index("EW")]
    _require_finite(primary)
    _require_finite(a_ew)
    return primary, a_ew


def _bootstrap(primary):
    n, contrasts = primary.shape
    sample = np.empty((BOOTSTRAP_RESAMPLES,contrasts), dtype=np.float64)
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    for start in range(0,BOOTSTRAP_RESAMPLES,BOOTSTRAP_CHUNK):
        stop = min(start+BOOTSTRAP_CHUNK,BOOTSTRAP_RESAMPLES)
        # One draw moves A and C, the four classes, and both primary contrasts together.
        indices = rng.integers(n,size=(stop-start,n),dtype=np.int64)
        sample[start:stop] = primary[indices].mean(axis=1)
    _require_finite(sample)
    ci = np.quantile(sample,CI_PROBS,axis=0,method="linear")
    _require_finite(ci)
    if np.any(ci[0]>ci[1]):
        raise ValueError("inverted confidence interval")
    return ci


def _describe(scores, chosen):
    scores = scores.reshape(-1,len(METHODS),len(METRICS))
    means = scores.mean(axis=0)
    _require_finite(means)
    ai = METHODS.index("adaptive")
    contrasts = {
        rival: {metric:float(np.mean(scores[:,ai,mi]-scores[:,METHODS.index(rival),mi]))
                for mi,metric in enumerate(METRICS)}
        for rival in BASELINES
    }
    _require_finite(np.asarray(list(map(list,(row.values() for row in contrasts.values())))))
    return {
        "rows": int(scores.shape[0]),
        "means": {
            method:{metric:float(means[i,j]) for j,metric in enumerate(METRICS)}
            for i,method in enumerate(METHODS)
        },
        "adaptive_minus": contrasts,
        "best_EW_selection_counts": {method:int(np.count_nonzero(chosen==i))
                                     for i,method in enumerate(BEST_CANDIDATES)},
        "scope": "Descriptive point summaries; only the registered primary contrasts have confirmatory CIs.",
    }


def summarize(rows):
    """Fixed primary placement A and A-minus-C interaction."""
    scores, chosen = _checked_rows(rows,PRIMARY_BLOCKS)
    primary, a_ew = _primary_block_values(scores)
    means = primary.mean(axis=0)
    ew_mean = a_ew.mean()
    _require_finite(np.asarray((means[0],means[1],ew_mean)))
    ci = _bootstrap(primary)
    primary_ex = {}
    for i,key in enumerate(PRIMARY_CONTRASTS):
        point = bool(means[i]<=TARGET_DELTA)
        upper = bool(ci[1,i]<0.0)
        primary_ex[key] = {"ex_delta":float(means[i]),"ci":[float(x) for x in ci[:,i]],
                           "point_at_or_below_target":point,"ci_upper_below_zero":upper,
                           "qualified_win":point and upper}
    direction = bool(ew_mean<0.0)
    go = all(row["qualified_win"] for row in primary_ex.values()) and direction
    by_placement = {p:_describe(scores[:,:,i],chosen[:,:,i]) for i,p in enumerate(PLACEMENTS)}
    by_class = {
        c: {p:_describe(scores[:,ci,pi],chosen[:,ci,pi]) for pi,p in enumerate(PLACEMENTS)}
        for ci,c in enumerate(CLASSES)
    }
    return {
        "classification": "GO" if go else "NO_GO",
        "go": go,
        "delta_sign": "ADAPTIVE minus per-row EW-selected best comparator; lower is better",
        "best_EW_candidate_and_exact_tie_order": list(BEST_CANDIDATES),
        "primary": {
            **primary_ex,
            "A_EW_direction_delta": float(ew_mean),
            "A_EW_direction_below_zero": direction,
            "threshold": TARGET_DELTA,
            "definitions": {"delta_A":"mean A EX contrast across equally weighted classes",
                            "interaction":"paired block delta_A minus delta_C, in EX"},
        },
        "by_placement": by_placement,
        "by_class": by_class,
        "checks": {
            "independent_blocks": PRIMARY_BLOCKS,
            "rows_per_class_placement": PRIMARY_BLOCKS,
            "complete_matched_blocks": True,
            "equal_class_weights": 0.25,
            "every_best_EW_EX_matches_EW_selected_comparator": True,
            "finite_ordered_intervals": True,
            "delta_A_ok": primary_ex["delta_A"]["qualified_win"],
            "interaction_ok": primary_ex["interaction"]["qualified_win"],
            "A_EW_direction_ok": direction,
        },
        "bootstrap": {
            "rng": "PCG64",
            "seed": BOOTSTRAP_SEED,
            "resamples": BOOTSTRAP_RESAMPLES,
            "unit": "one block carrying all four classes and three placements, paired for both primary contrasts",
            "two_sided_ci_level": CI_LEVEL,
            "percentile_probabilities": list(CI_PROBS),
            "quantile_method": "linear",
        },
    }


def precision(rows):
    """Three-block EX forecast; primary sample remains 32 matched blocks."""
    scores,_ = _checked_rows(rows,CALIBRATION_BLOCKS)
    values,_ = _primary_block_values(scores)
    sd = values.std(axis=0,ddof=1)
    half = FORECAST_Z*sd/math.sqrt(PRIMARY_BLOCKS)
    _require_finite(half)
    details = {
        key:{"sd_of_paired_block_delta":float(sd[i]),"forecast_halfwidth":float(half[i]),
             "sufficient":bool(half[i]<=HALFWIDTH_GUIDE)}
        for i,key in enumerate(PRIMARY_CONTRASTS)
    }
    sufficient = all(row["sufficient"] for row in details.values())
    return {
        "classification": "PRECISION_OK" if sufficient else "PILOT_ONLY",
        "sufficient_precision": sufficient,
        "calibration_blocks": CALIBRATION_BLOCKS,
        "primary_blocks_fixed": PRIMARY_BLOCKS,
        "metric": "EX",
        "z_two_sided": FORECAST_Z,
        "maximum_halfwidth": HALFWIDTH_GUIDE,
        "contrasts": details,
        "scope": "Forecast from three paired blocks; does not change primary n or test outcomes.",
    }
