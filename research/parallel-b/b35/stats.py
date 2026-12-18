"""B3.5 independent paired safe-routing statistics; no fixture/router dependencies."""

from __future__ import annotations

import math
from numbers import Integral, Real
from statistics import NormalDist

import numpy as np


CLASSES = ("H1", "H2", "H3", "H4")
PLACEMENTS = ("A", "C")
METHODS = ("best_no_route", "r1", "safe_route")
METRICS = ("EW", "X0", "X1", "X2")
X_METRICS = METRICS[1:]
CONTRASTS = ("C_X0", "A_X0", "C_X12")
PRIMARY_BLOCKS = 32
CALIBRATION_BLOCKS = 3
BOOTSTRAP_RESAMPLES = 50_000
BOOTSTRAP_SEED = 0xB3503208
BOOTSTRAP_CHUNK = 512
CI_LEVEL = 59/60
CI_PROBS = (1/120,119/120)
MEAN_THRESHOLDS = (-.010,.0025,-.005)
UPPER_THRESHOLDS = (0.,.005,0.)
UPPER_INCLUSIVE = (False,True,False)
FORECAST_Z = NormalDist().inv_cdf(CI_PROBS[1])
HALFWIDTH_GUIDE = .010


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
        vectors = []
        prefix = f"{block}/{cls}/{p}"
        for method in METHODS:
            fields = row.get(method)
            if not isinstance(fields,dict):
                raise ValueError(f"{prefix}: missing {method} metrics")
            vectors.append([_number(fields.get(m),f"{prefix}/{method}/{m}") for m in METRICS])
        flag = row.get("route_selected")
        if type(flag) is not bool:
            raise ValueError(f"{prefix}: route_selected must be a boolean")
        # No tolerance or output metric is used in the decision. Exact EW tie
        # means retain the best_no_route record and all its associated metrics.
        expected = vectors[1][0]<vectors[0][0]
        if flag!=expected:
            raise ValueError(f"{prefix}: route flag disagrees with exact EW guard/tie")
        if vectors[2]!=vectors[int(expected)]:
            raise ValueError(f"{prefix}: SafeRoute does not match all metrics of the chosen record")
        records[cls,p] = (vectors,flag)
    if len(blocks)!=n or any(r.keys()!=keys for r in blocks.values()):
        raise ValueError(f"each of {n} unique blocks must contain all 8 class/placement combinations once")
    block_ids = sorted(blocks)
    # [block,class,placement,method,metric]
    scores = np.asarray([[[blocks[i][c,p][0] for p in PLACEMENTS] for c in CLASSES] for i in block_ids],
                        dtype=np.float64)
    chosen = np.asarray([[[blocks[i][c,p][1] for p in PLACEMENTS] for c in CLASSES] for i in block_ids],
                        dtype=np.bool_)
    return scores,chosen


def _primary_block_values(scores):
    delta = (scores[...,2,:]-scores[...,0,:]).mean(axis=1)
    # Oldest comparison unit remains the block; equal class weight within it.
    a,c = PLACEMENTS.index("A"),PLACEMENTS.index("C")
    x0,x1,x2 = (METRICS.index(m) for m in X_METRICS)
    primary = np.column_stack((delta[:,c,x0],delta[:,a,x0],.5*delta[:,c,x1]+.5*delta[:,c,x2]))
    _require_finite(primary)
    return primary


def _bootstrap(primary):
    n,contrasts = primary.shape
    sample = np.empty((BOOTSTRAP_RESAMPLES,contrasts),dtype=np.float64)
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    for start in range(0,BOOTSTRAP_RESAMPLES,BOOTSTRAP_CHUNK):
        stop = min(start+BOOTSTRAP_CHUNK,BOOTSTRAP_RESAMPLES)
        # One block draw carries both placements, all four classes and all inputs.
        indices = rng.integers(n,size=(stop-start,n),dtype=np.int64)
        sample[start:stop] = primary[indices].mean(axis=1)
    _require_finite(sample)
    ci = np.quantile(sample,CI_PROBS,axis=0,method="linear")
    _require_finite(ci)
    if np.any(ci[0]>ci[1]):
        raise ValueError("inverted confidence interval")
    return ci


def _summary_values(delta):
    if not delta.size:
        return {"rows":0,"mean_delta":None,"median_delta":None,"p95_delta":None,"max_delta":None,"min_delta":None}
    md,p95 = np.quantile(delta,(.5,.95),method="linear")
    vals=np.asarray((delta.mean(),md,p95,delta.max(),delta.min()))
    _require_finite(vals)
    return {"rows":int(delta.size),"mean_delta":float(vals[0]),"median_delta":float(vals[1]),
            "p95_delta":float(vals[2]),"max_delta":float(vals[3]),"min_delta":float(vals[4])}


def _sign_summary(delta):
    return {**_summary_values(delta),"harm_rows":int(np.count_nonzero(delta>0)),
            "tie_rows":int(np.count_nonzero(delta==0)),"improved_rows":int(np.count_nonzero(delta<0))}


def _describe(scores,chosen):
    scores = scores.reshape(-1,len(METHODS),len(METRICS))
    switches = chosen.reshape(-1)
    means = scores.mean(axis=0)
    _require_finite(means)
    raw = scores[:,1,:]-scores[:,0,:]
    active = scores[:,2,:]-scores[:,0,:]
    n = len(switches)
    switched = int(np.count_nonzero(switches))
    x_scopes = {}
    for key in X_METRICS:
        mi = METRICS.index(key)
        used = active[switches,mi]
        signed = _sign_summary(used)
        harms_only = _summary_values(used[used>0])
        x_scopes[key] = {
            "signed_delta_among_switched": signed,
            "positive_harms_only": harms_only,
            "opposite_EW_better_EX_worse_all_rows": int(np.count_nonzero((active[:,0]<0)&(active[:,mi]>0))),
            "opposite_EW_better_EX_worse_raw_R1": int(np.count_nonzero((raw[:,0]<0)&(raw[:,mi]>0))),
        }
    return {
        "rows":int(n),
        "route_selected_rows":switched,
        "route_selected_fraction":switched/n,
        "retained_best_no_route_rows":int(n-switched),
        "means": {
            method:{metric:float(means[i,j]) for j,metric in enumerate(METRICS)}
            for i,method in enumerate(METHODS)
        },
        "safe_minus_best_no_route": {m:_sign_summary(active[:,i]) for i,m in enumerate(METRICS)},
        "raw_R1_minus_best_no_route": {m:_sign_summary(raw[:,i]) for i,m in enumerate(METRICS)},
        "switched_EX": x_scopes,
        "scope": "Descriptive. EX deltas retain signs; only strictly positive deltas are harms.",
    }


def summarize(rows):
    """Fixed paired SafeRoute test on C/X0, A/X0 and held-out C mean(X1,X2)."""
    scores,chosen = _checked_rows(rows,PRIMARY_BLOCKS)
    primary = _primary_block_values(scores)
    means = primary.mean(axis=0)
    _require_finite(means)
    ci = _bootstrap(primary)
    contrasts = {}
    for i,name in enumerate(CONTRASTS):
        point = bool(means[i]<=MEAN_THRESHOLDS[i])
        upper = bool(ci[1,i]<=UPPER_THRESHOLDS[i] if UPPER_INCLUSIVE[i] else ci[1,i]<UPPER_THRESHOLDS[i])
        contrasts[name] = {
            "ex_delta":float(means[i]),"ci":[float(x) for x in ci[:,i]],
            "mean_threshold":MEAN_THRESHOLDS[i],"upper_threshold":UPPER_THRESHOLDS[i],
            "upper_inclusive":UPPER_INCLUSIVE[i],
            "point_at_or_below_threshold":point,"ci_upper_ok":upper,"qualified_win":point and upper,
        }
    go = all(row["qualified_win"] for row in contrasts.values())
    by_placement = {p:_describe(scores[:,:,j],chosen[:,:,j]) for j,p in enumerate(PLACEMENTS)}
    by_class = {
        c:{p:_describe(scores[:,cl,pl],chosen[:,cl,pl]) for pl,p in enumerate(PLACEMENTS)}
        for cl,c in enumerate(CLASSES)
    }
    zero = {}
    for i,name in enumerate(CONTRASTS):
        p = name[0]
        zero[name]={"all_matched_block_deltas_zero":bool(np.all(primary[:,i]==0.0)),
                    "no_switches_in_placement":by_placement[p]["route_selected_rows"]==0}
    zero_warnings = [
        f"{name}: zero differences under an unchanged guarded output do not test the harm of switching."
        if flags["no_switches_in_placement"] else
        f"{name}: all block means are zero; cancellations are possible, so inspect switched-row harm."
        for name,flags in zero.items() if any(flags.values())
    ]
    return {
        "classification":"GO" if go else "NO_GO",
        "go":go,
        "delta_sign":"SafeRoute minus BestNoRoute; lower is better",
        "primary":contrasts,
        "by_placement":by_placement,
        "by_class":by_class,
        "zero_delta_scope":{"flags":zero,"warnings":zero_warnings},
        "checks":{
            "independent_blocks":PRIMARY_BLOCKS,
            "rows_per_class_placement":PRIMARY_BLOCKS,
            "complete_matched_blocks":True,
            "equal_class_weights":.25,
            "every_safe_route_matches_exact_EW_selected_record_and_flag":True,
            "finite_ordered_intervals":True,
            "C_X0_ok":contrasts["C_X0"]["qualified_win"],
            "A_X0_ok":contrasts["A_X0"]["qualified_win"],
            "C_X12_ok":contrasts["C_X12"]["qualified_win"],
        },
        "bootstrap":{
            "rng":"PCG64","seed":BOOTSTRAP_SEED,"resamples":BOOTSTRAP_RESAMPLES,
            "unit":"one matched block carrying all four classes, both placements and all three primary contrasts",
            "two_sided_ci_level":CI_LEVEL,"percentile_probabilities":list(CI_PROBS),
            "quantile_method":"linear",
        },
    }


def precision(rows):
    """Forecast 32-block primary precision from exactly three matched blocks."""
    scores,_ = _checked_rows(rows,CALIBRATION_BLOCKS)
    values = _primary_block_values(scores)
    sd = values.std(axis=0,ddof=1)
    half = FORECAST_Z*sd/math.sqrt(PRIMARY_BLOCKS)
    _require_finite(half)
    details = {
        name:{"sd_of_paired_block_delta":float(sd[i]),"forecast_halfwidth":float(half[i]),
              "sufficient":bool(half[i]<=HALFWIDTH_GUIDE)}
        for i,name in enumerate(CONTRASTS)
    }
    sufficient = all(row["sufficient"] for row in details.values())
    return {
        "classification":"PRECISION_OK" if sufficient else "PILOT_ONLY",
        "sufficient_precision":sufficient,
        "calibration_blocks":CALIBRATION_BLOCKS,"primary_blocks_fixed":PRIMARY_BLOCKS,
        "z_two_sided":FORECAST_Z,"maximum_halfwidth":HALFWIDTH_GUIDE,
        "contrasts":details,
        "scope":"Forecast from three paired blocks; does not change primary n or test outcomes.",
    }
