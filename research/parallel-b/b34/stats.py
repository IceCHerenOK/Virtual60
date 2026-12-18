"""B3.4 independent paired-block statistics; no fixture/router dependencies."""

from __future__ import annotations

import math
from numbers import Integral, Real
from statistics import NormalDist

import numpy as np


CLASSES = ("H1", "H2", "H3", "H4")
PLACEMENTS = ("A", "C")
METHODS = ("global4", "best_uniform", "adaptive", "no_route", "random", "r1", "best_no_route", "safe_route")
CONTROLS = ("best_no_route", "no_route", "random")
METRICS = ("EW", "EX")
BEST_NO_ROUTE_ORDER = ("best_uniform", "adaptive")
SAFE_ROUTE_ORDER = ("best_no_route", "r1")
PRIMARY_BLOCKS = 24
CALIBRATION_BLOCKS = 3
BOOTSTRAP_RESAMPLES = 50_000
BOOTSTRAP_SEED = 0xB3402408
BOOTSTRAP_CHUNK = 512
CI_LEVEL = 59/60
CI_PROBS = (1/120,119/120)
TARGET_DELTA = -0.010
MIN_Q_DENOMINATOR = 0.010
FORECAST_Z = NormalDist().inv_cdf(CI_PROBS[1])
HALFWIDTH_GUIDE = 0.010
MI = {method:i for i,method in enumerate(METHODS)}


def _number(value,name):
    if isinstance(value,(bool,np.bool_)) or not isinstance(value,Real):
        raise ValueError(f"{name}: numeric metric required")
    value = float(value)
    if not math.isfinite(value) or value<0:
        raise ValueError(f"{name}: expected finite nonnegative metric")
    return value


def _require_finite(a):
    if not np.isfinite(a).all():
        raise ValueError("nonfinite statistics")


def _checked_rows(rows,n):
    if not isinstance(rows,(list,tuple)) or len(rows)!=n*len(CLASSES)*len(PLACEMENTS):
        raise ValueError(f"expected exactly {n} matched blocks × {len(CLASSES)} classes × {len(PLACEMENTS)} placements")
    keys = {(c,p) for c in CLASSES for p in PLACEMENTS}
    blocks = {}
    for row in rows:
        if not isinstance(row,dict):
            raise ValueError("each block row must be a dict")
        block,cls,p = row.get("block"),row.get("cls"),row.get("placement")
        if isinstance(block,(bool,np.bool_)) or not isinstance(block,Integral):
            raise ValueError("block ID must be an integer")
        if not isinstance(cls,str) or not isinstance(p,str) or (cls,p) not in keys:
            raise ValueError("unknown or missing class or placement")
        records = blocks.setdefault(int(block),{})
        if (cls,p) in records:
            raise ValueError(f"duplicate block/class/placement: {block}/{cls}/{p}")
        metrics = {}
        prefix = f"{block}/{cls}/{p}"
        for method in METHODS:
            fields = row.get(method)
            if not isinstance(fields,dict):
                raise ValueError(f"{prefix}: missing {method} metrics")
            metrics[method] = [_number(fields.get(m),f"{prefix}/{method}/{m}") for m in METRICS]
        # Inputs are exact EW values; both EW and EX come from the chosen wire.
        best = min(BEST_NO_ROUTE_ORDER,key=lambda name:metrics[name][0])
        if metrics["best_no_route"]!=metrics[best]:
            raise ValueError(f"{prefix}: best_no_route EW/EX disagree with exact EW-selected {best}")
        safe = min(SAFE_ROUTE_ORDER,key=lambda name:metrics[name][0])
        if metrics["safe_route"]!=metrics[safe]:
            raise ValueError(f"{prefix}: safe_route EW/EX disagree with exact EW-selected {safe}")
        scores = [metrics[m] for m in METHODS]
        selection = (BEST_NO_ROUTE_ORDER.index(best),SAFE_ROUTE_ORDER.index(safe))
        records[cls,p] = (scores,selection)
    if len(blocks)!=n or any(r.keys()!=keys for r in blocks.values()):
        raise ValueError(f"each of {n} unique blocks must contain all 8 class/placement combinations once")
    block_ids = sorted(blocks)
    # [block,class,placement,method,metric] for scores.
    scores = np.asarray([[[blocks[i][c,p][0] for p in PLACEMENTS] for c in CLASSES] for i in block_ids],
                        dtype=np.float64)
    chosen = np.asarray([[[blocks[i][c,p][1] for p in PLACEMENTS] for c in CLASSES] for i in block_ids],
                        dtype=np.int64)
    return scores,chosen


def _block_c(scores):
    placement_c = scores[:,:,PLACEMENTS.index("C"),:,:]
    controls = np.take(placement_c,[MI[m] for m in CONTROLS],axis=2)
    delta = (placement_c[:,:,MI["r1"]:MI["r1"]+1,:]-controls).mean(axis=1)
    _require_finite(delta)
    # One row per independent block, after averaging its equally weighted classes.
    return delta[:,:,METRICS.index("EX")],delta[:,0,METRICS.index("EW")]


def _bootstrap(primary):
    n,contrasts = primary.shape
    sample = np.empty((BOOTSTRAP_RESAMPLES,contrasts),dtype=np.float64)
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    for start in range(0,BOOTSTRAP_RESAMPLES,BOOTSTRAP_CHUNK):
        stop = min(start+BOOTSTRAP_CHUNK,BOOTSTRAP_RESAMPLES)
        # One draw moves all four classes and the three contrasts together.
        indices = rng.integers(n,size=(stop-start,n),dtype=np.int64)
        sample[start:stop] = primary[indices].mean(axis=1)
    _require_finite(sample)
    ci = np.quantile(sample,CI_PROBS,axis=0,method="linear")
    _require_finite(ci)
    if np.any(ci[0]>ci[1]):
        raise ValueError("inverted confidence interval")
    return ci


def _diff_summary(a):
    mean = a.mean()
    _require_finite(np.asarray((mean,)))
    return {
        "mean_delta": float(mean),
        "max_delta": float(a.max()),
        "harm_rows": int(np.count_nonzero(a>0)),
        "tie_rows": int(np.count_nonzero(a==0)),
        "improved_rows": int(np.count_nonzero(a<0)),
        "rows": int(a.size),
    }


def _describe(scores,chosen):
    scores = scores.reshape(-1,len(METHODS),len(METRICS))
    chosen = chosen.reshape(-1,2)
    means = scores.mean(axis=0)
    _require_finite(means)
    return {
        "rows": int(scores.shape[0]),
        "means": {
            method:{metric:float(means[i,j]) for j,metric in enumerate(METRICS)}
            for i,method in enumerate(METHODS)
        },
        "R1_minus": {
            rival:{metric:_diff_summary(scores[:,MI["r1"],mi]-scores[:,MI[rival],mi])
                   for mi,metric in enumerate(METRICS)}
            for rival in (*CONTROLS,"adaptive","best_uniform")
        },
        "safe_minus": {
            rival:{metric:_diff_summary(scores[:,MI["safe_route"],mi]-scores[:,MI[rival],mi])
                   for mi,metric in enumerate(METRICS)}
            for rival in ("best_no_route","adaptive")
        },
        "selected_counts": {
            "best_no_route": {method:int(np.count_nonzero(chosen[:,0]==i))
                              for i,method in enumerate(BEST_NO_ROUTE_ORDER)},
            "safe_route": {method:int(np.count_nonzero(chosen[:,1]==i))
                           for i,method in enumerate(SAFE_ROUTE_ORDER)},
        },
        "scope": "Descriptive. Positive EX delta is harm, not a resampled independent endpoint.",
    }


def _recovery(scores):
    # This is a ratio of aggregate EX means, not an average of per-record ratios.
    values = scores.mean(axis=(0,1))
    _require_finite(values)
    ra,rc = (PLACEMENTS.index(p) for p in ("A","C"))
    ex = METRICS.index("EX")
    a = values[ra,MI["adaptive"],ex]
    c = values[rc,MI["adaptive"],ex]
    routed = values[rc,MI["r1"],ex]
    denominator = float(c-a)
    numerator = float(c-routed)
    valid = denominator >= MIN_Q_DENOMINATOR
    value = numerator/denominator if valid else None
    if value is not None and not math.isfinite(value):
        raise ValueError("nonfinite recovery fraction")
    return {"Q":value,"numerator":numerator,"denominator":denominator,
            "minimum_denominator":MIN_Q_DENOMINATOR,
            "available":valid,
            "formula":"(adaptive_C EX - R1_C EX) / (adaptive_C EX - adaptive_A EX), aggregate means",
            "scope":"Descriptive and unclipped; negative and above-one Q retained."}


def summarize(rows):
    """Fixed C-placement primary route test; A and per-class summaries descriptive."""
    scores,chosen = _checked_rows(rows,PRIMARY_BLOCKS)
    primary,ew = _block_c(scores)
    means = primary.mean(axis=0)
    ew_mean = ew.mean()
    _require_finite(np.asarray((*means,ew_mean)))
    ci = _bootstrap(primary)
    vs={}
    for i,name in enumerate(CONTROLS):
        point = bool(means[i]<=TARGET_DELTA)
        upper = bool(ci[1,i]<0.0)
        vs[name] = {"ex_delta":float(means[i]),"ci":[float(x) for x in ci[:,i]],
                    "point_at_or_below_target":point,"ci_upper_below_zero":upper,
                    "qualified_win":point and upper}
    direction = bool(ew_mean<0.0)
    go = all(row["qualified_win"] for row in vs.values()) and direction
    by_placement = {p:_describe(scores[:,:,j],chosen[:,:,j]) for j,p in enumerate(PLACEMENTS)}
    by_class = {
        c: {p:_describe(scores[:,cl,pl],chosen[:,cl,pl]) for pl,p in enumerate(PLACEMENTS)}
        for cl,c in enumerate(CLASSES)
    }
    return {
        "classification":"GO" if go else "NO_GO",
        "go":go,
        "delta_sign":"R1 minus named comparator; lower is better",
        "primary_C":{
            "vs":vs,
            "EX_threshold":TARGET_DELTA,
            "EW_direction_delta_R1_minus_best_no_route":float(ew_mean),
            "EW_direction_below_zero":direction,
        },
        "Q_recovery":_recovery(scores),
        "A_harms":{"R1_minus":by_placement["A"]["R1_minus"],
                   "safe_minus":by_placement["A"]["safe_minus"]},
        "by_placement":by_placement,
        "by_class":by_class,
        "exact_EW_tie_orders":{"best_no_route":list(BEST_NO_ROUTE_ORDER),"safe_route":list(SAFE_ROUTE_ORDER)},
        "checks":{
            "independent_blocks":PRIMARY_BLOCKS,
            "rows_per_class_placement":PRIMARY_BLOCKS,
            "complete_matched_blocks":True,
            "equal_class_weights":0.25,
            "every_best_no_route_and_safe_route_matches_exact_EW_selected_comparator":True,
            "finite_ordered_intervals":True,
            "all_three_C_EX_wins":all(row["qualified_win"] for row in vs.values()),
            "C_EW_direction_ok":direction,
        },
        "bootstrap":{
            "rng":"PCG64","seed":BOOTSTRAP_SEED,"resamples":BOOTSTRAP_RESAMPLES,
            "unit":"one matched block carrying all four classes and all three C contrasts",
            "two_sided_ci_level":CI_LEVEL,"percentile_probabilities":list(CI_PROBS),
            "quantile_method":"linear",
        },
    }


def precision(rows):
    """Forecast 24-block primary precision from exactly three matched blocks."""
    scores,_ = _checked_rows(rows,CALIBRATION_BLOCKS)
    values,_ = _block_c(scores)
    sd = values.std(axis=0,ddof=1)
    half = FORECAST_Z*sd/math.sqrt(PRIMARY_BLOCKS)
    _require_finite(half)
    details = {
        name:{"sd_of_paired_block_delta":float(sd[i]),"forecast_halfwidth":float(half[i]),
              "sufficient":bool(half[i]<=HALFWIDTH_GUIDE)}
        for i,name in enumerate(CONTROLS)
    }
    sufficient = all(row["sufficient"] for row in details.values())
    return {
        "classification":"PRECISION_OK" if sufficient else "PILOT_ONLY",
        "sufficient_precision":sufficient,
        "calibration_blocks":CALIBRATION_BLOCKS,"primary_blocks_fixed":PRIMARY_BLOCKS,
        "placement":"C","metric":"EX","z_two_sided":FORECAST_Z,"maximum_halfwidth":HALFWIDTH_GUIDE,
        "versus":details,
        "scope":"Forecast from three paired blocks; does not change primary n or test outcomes.",
    }
