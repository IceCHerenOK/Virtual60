"""V24.6 paired ratio bootstrap. Inputs are sums, accuracy is a fraction.
Within each language, pool positions before averaging languages 50:50.
A missing language invalidates a whole paired draw for that subgroup.
"""
import numpy as np


SEED, REPS, MIN_VALID = 2462026, 50_000, 49_900
ORDERS = (2461, 2462, 2463, 2464)
ARMS = ("J", "F", "T", "P", "H")
KEYS = ("C",) + tuple(f"{a}{o}" for a in ARMS for o in ORDERS)
GROUPS = {"all": (0,1,2,3), "rare": (0,1), "zero": (0,), "few": (1,),
          "mid": (2,), "common": (2,3), "frequent": (3,)}
PRIMARY = ("P-J", "H-J", "P-C", "H-C")
PAIRS = PRIMARY + ("J-C", "F-J", "T-J", "P-F", "P-T", "F-C", "T-C", "H-P", "interaction")


def _validate_counts(counts):
    c = np.asarray(counts)
    if (c.shape != (32,4) or c.dtype.kind not in "iu" or (c < 0).any()
            or (c > 8192).any() or (c.sum(axis=1) != 8192).any()):
        raise ValueError("counts must be nonnegative integer [32,4], 8192 per book")
    return c.astype(np.int64)


def _validate(data, counts, metric):
    if not isinstance(data, dict) or set(data) != set(KEYS):
        raise ValueError(f"{metric}: expected C and all 20 runs")
    values = []
    for label in KEYS:
        x = np.asarray(data[label])
        if x.shape != (32,4) or x.dtype.kind not in "iuf":
            raise ValueError(f"{metric}/{label}: expected real [32,4] sums")
        x = x.astype(np.float64, copy=False)
        # A finite cell must also survive sums across bins, books, orders
        # and contrasts. Do not turn numeric corruption into a missing rate.
        if (not np.isfinite(x).all() or (x < 0).any() or x[counts == 0].any()
                or (x > np.finfo(np.float64).max/65536).any()):
            raise ValueError(f"{metric}/{label}: invalid sum or nonzero empty cell")
        if metric == "acc" and ((x > counts).any() or (x != np.floor(x)).any()):
            raise ValueError(f"{label}: expected integer hit counts in [0, counts]")
        values.append(x)
    return np.stack(values)


def _draws():
    rng = np.random.Generator(np.random.PCG64(SEED))
    result = []
    for n in (16,16,4):
        ids = rng.integers(0,n,size=(REPS,n))
        result.append(np.stack([(ids == j).sum(1) for j in range(n)],1).astype("u1"))
    return result


def _contrasts(means):
    diffs = {p: means[p[0]] - means[p[2]] for p in PAIRS[:-1]}
    diffs["interaction"] = diffs["P-F"] - diffs["T-J"]
    return diffs


def _aggregate(values, order_weights):
    # values [samples, runs], order_weights [samples, 4], same order draw for all arms.
    runs = values[:,1:].reshape(-1,len(ARMS),4)
    avg = np.einsum("nai,ni->an", runs, order_weights)
    return {"C": values[:,0], **dict(zip(ARMS,avg))}


def _bootstrap(sums, counts, draws):
    ru, en, orders = draws
    # Compute pooled ratios for all runs of both metrics with the same book weights.
    denominators = (ru @ counts[:16], en @ counts[16:])
    valid = np.flatnonzero((denominators[0] > 0) & (denominators[1] > 0))
    samples = np.empty((2,len(PAIRS),len(valid)))
    flat = sums.reshape(-1,32).T.copy()
    for start in range(0,len(valid),4096):
        sl = slice(start,start+4096)
        ix = valid[sl]
        weights = np.concatenate([ru[ix] / denominators[0][ix,None],
                                  en[ix] / denominators[1][ix,None]],axis=1) * .5
        values = (weights @ flat).reshape(len(ix),2,len(KEYS))
        ow = orders[ix] / 4.
        for m in range(2):
            samples[m,:,sl] = np.stack(list(_contrasts(_aggregate(values[:,m],ow)).values()))
    if not np.isfinite(samples).all():
        raise ValueError("Nonfinite bootstrap draw")
    return samples


def _finite(x):
    return float(x) if np.isfinite(x) else None


def _point(x):
    return {"mean": _finite(x.mean()), "ru": _finite(x[0]), "en": _finite(x[1])}


def _report(sums, counts, samples, metric):
    totals = sums.reshape(len(KEYS),2,16).sum(2).T
    denom = counts.reshape(2,16).sum(1)
    rates = np.divide(totals, denom[:,None], out=np.full_like(totals,np.nan),
                      where=denom[:,None] > 0)
    means = _aggregate(rates,np.full((2,4),.25))
    points = _contrasts(means)
    # Dropping a book affects only the numerator and denominator of its language.
    lang = np.arange(32)//16
    remaining = denom[lang] - counts
    adjusted = np.divide(totals[lang]-sums.T,remaining[:,None],
                         out=np.full((32,len(KEYS)),np.nan),where=remaining[:,None]>0)
    by_book = _contrasts(_aggregate((adjusted+rates[1-lang])*.5,np.full((32,4),.25)))
    by_order = _contrasts(_aggregate(np.tile(rates.mean(0),(4,1)),(1-np.eye(4))/3))
    valid = samples.shape[1]
    result = {
        "valid_replicates": valid, "invalid_replicates": REPS-valid,
        "eligible": valid >= MIN_VALID,
        "counts": {"ru": int(denom[0]), "en": int(denom[1])},
        "means": {arm: _point(x) for arm,x in means.items()},
        "runs": {label: _point(rates[:,i]) for i,label in enumerate(KEYS)},
        "contrasts": {},
    }
    for i,key in enumerate(PAIRS):
        primary = metric == "bpt" and key in PRIMARY
        q = .0125 if primary else .025
        low,high = (np.quantile(samples[i],[q,1-q],method="linear").tolist()
                    if valid else (None,None))
        if valid and not (np.isfinite(low) and np.isfinite(high) and low<=high):
            raise ValueError("Invalid percentile interval")
        row = _point(points[key])
        row["ci"] = {"level": .975 if primary else .95, "low": low, "high": high}
        row["leave_one_out"] = {
            "book": [_finite(x) for x in by_book[key]],
            "order": {str(o): _finite(x) for o,x in zip(ORDERS,by_order[key])},
        }
        result["contrasts"][key] = row
    return result


def analyze(bpt, acc, counts):
    """JSON-native report. Check group eligible before applying any decision rule.
    Missing points and intervals are None. For 1..49899 valid draws the interval
    remains descriptive only. No scientific success decision is made here.
    """
    c = _validate_counts(counts)
    sums = np.stack([_validate(bpt,c,"bpt"),_validate(acc,c,"acc")])
    draws = _draws()
    out = {"bpt": {}, "acc": {}, "design": {
        "seed": SEED, "generator": "PCG64", "replicates": REPS, "min_valid": MIN_VALID,
        "quantile": "linear", "method": "two-sided percentile", "orders": list(ORDERS),
        "draw_order": ["ru_books","en_books","orders"], "book_order": "0..15 RU, 16..31 EN",
        "bins": ["0","1-15","16-99","100+"], "groups": {k:list(v) for k,v in GROUPS.items()},
        "language_weights": [.5,.5], "within_language": "ratio of sums",
        "accuracy_unit": "fraction", "direction": "left minus right",
        "interaction": "P-F-T+J", "baseline_checkpoints": 1,
        "limitation": "C is fixed. Intervals exclude variability across baseline training runs.",
    }}
    for group,idx in GROUPS.items():
        n = c[:,idx].sum(-1)
        x = sums[:,:,:,idx].sum(-1)
        samples = _bootstrap(x,n,draws)
        for i,metric in enumerate(("bpt","acc")):
            out[metric][group] = _report(x[i],n,samples[i],metric)
    return out
