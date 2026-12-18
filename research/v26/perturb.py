"""Independent exact Walsh sparse-patch witness, no main run on import."""

from __future__ import annotations

import hashlib
from numbers import Integral


CHECK_BUDGET = 16
DELTA = 7


class PerturbationError(ValueError):
    pass


def _require(condition, message):
    if not condition:
        raise PerturbationError(message)


def _int(value, label):
    _require(isinstance(value,Integral) and not isinstance(value,bool),f"{label} must be an exact integer")
    return int(value)


def _patch(n):
    # Fixed by size alone and on a cell of the original lower triangle.
    return (n-1,n//3,DELTA)


def _walsh_sign(row,col,width):
    # Independent from the runtime's integer bit popcount: count overlaps in two
    # fixed-width binary character strings. Leading zero characters add nothing.
    rows=format(row,f"0{width}b")
    cols=format(col,f"0{width}b")
    odd=sum(a==b=="1" for a,b in zip(rows,cols,strict=True))%2
    return -1 if odd else 1


def _sign(n,a,b,i,j):
    width=max(1,n.bit_length()-1)
    return _walsh_sign(a,i,width)*_walsh_sign(b,j,width)


def _striped_selection(positive,negative):
    count=len(positive)+len(negative)
    target=min(count,CHECK_BUDGET)
    _require(positive and negative,"Supplied addresses do not witness both signs of the fixed patch")
    if count>=CHECK_BUDGET:
        _require(len(positive)>=8 and len(negative)>=8,"Cannot form the preregistered balanced 8+8 prefix checks")

    def evenly(indices,how_many):
        # Fixed source-order midpoints across each sign group; no numerical output is consulted.
        return [indices[((2*t+1)*len(indices))//(2*how_many)] for t in range(how_many)]

    if count>=CHECK_BUDGET:
        chosen=evenly(positive,8)+evenly(negative,8)
    else:
        chosen=positive+negative
    chosen.sort()
    _require(len(chosen)==len(set(chosen))==target,"Invalid deterministic check subsample")
    return chosen


def _tiny_dense_witness():
    # A separate, deliberately tiny dense demonstration. It uses recursion of
    # Sylvester blocks to make H, and explicit exact integer matrix products.
    n=4
    H=[[1]]
    while len(H)<n:
        top=[r+r for r in H]
        bottom=[r+[-x for x in r] for r in H]
        H=top+bottom
    original=[[max(i+1-j,0) for j in range(n)] for i in range(n)]
    mutated=[r.copy() for r in original]
    i,j,delta=_patch(n)
    mutated[i][j]+=delta
    changes=[(r,c,mutated[r][c]-original[r][c]) for r in range(n) for c in range(n)
             if mutated[r][c]!=original[r][c]]
    _require(changes==[(i,j,delta)],"Tiny dense witness did not change exactly one L entry")

    def transform(A):
        left=[[sum(H[a][r]*A[r][c] for r in range(n)) for c in range(n)] for a in range(n)]
        return [[sum(left[a][c]*H[b][c] for c in range(n)) for b in range(n)] for a in range(n)]

    prior,after=transform(original),transform(mutated)
    plus=minus=0
    for a in range(n):
        for b in range(n):
            observed=after[a][b]-prior[a][b]
            analytic=delta*_sign(n,a,b,i,j)
            _require(observed==analytic and abs(observed)==delta,
                     f"Tiny dense Walsh update disagrees at ({a},{b})")
            plus+=observed>0
            minus+=observed<0
    return {"n":n,"physically_changed_L_entries":1,"verified_dense_output_entries":n*n,
            "positive_changes":plus,"negative_changes":minus,"sparse_patch":list((i,j,delta)),
            "independent_dense_construction":"Sylvester block doubling and two plain integer matrix products"}


def verify(n,addresses,base_values,point):
    """Predict all rank-one updates, then call the genuinely patched prefix on ≤16.

    n is the SIDE of H, not its exponent. Addresses and base_values are in the
    same frozen order, and baselines must already be exact integer answers. No
    unpatched prefix calls are made here. `point(n,a,b,patch=(i,j,delta))` is the
    runtime implementation; its result must match exactly on the tested subset.
    """
    n=_int(n,"n")
    _require(n>=2 and n&(n-1)==0,"n must be a dyadic matrix side of at least two")
    _require(callable(point),"point must be callable")
    addresses=tuple(addresses)
    baseline=tuple(base_values)
    _require(bool(addresses) and len(addresses)==len(baseline),"Missing addresses or mismatched exact baseline length")
    i,j,delta=_patch(n)
    rows=[]
    positive=[]
    negative=[]
    proof=hashlib.sha256()
    seen=set()
    for offset,pair in enumerate(addresses):
        coord=tuple(pair)
        _require(len(coord)==2,f"Invalid address shape at input index {offset}")
        a,b=(_int(coord[0],"a"),_int(coord[1],"b"))
        _require(0<=a<n and 0<=b<n,f"Address outside matrix side at input index {offset}")
        old=_int(baseline[offset],"baseline value")
        sign=_sign(n,a,b,i,j)
        diff=delta*sign
        predicted=old+diff
        _require(predicted-old==diff and abs(diff)==abs(delta),"Nonexact rank-one integer correction")
        (positive if sign>0 else negative).append(offset)
        rows.append((a,b,old,predicted,diff))
        seen.add((a,b))
        proof.update(f"{a},{b},{old},{predicted}\n".encode("ascii"))

    selected=_striped_selection(positive,negative)
    observed_plus=observed_minus=0
    read_pairs=[]
    for offset in selected:
        a,b,old,expected,diff=rows[offset]
        observed=_int(point(n,a,b,patch=(i,j,delta)),"patched prefix value")
        changed=observed-old
        _require(observed==expected and changed==diff,
                 f"Patched prefix mismatch at input index {offset}, coordinate ({a},{b}): "
                 f"expected value {expected} change {diff}, observed value {observed} change {changed}")
        observed_plus+=changed>0
        observed_minus+=changed<0
        read_pairs.append([a,b])
    _require(observed_plus and observed_minus,"Actual patched prefix checks did not cover both signs")
    return {"status":"VERIFIED","n":n,"patch":[i,j,delta],
            "patch_applies_to":"one post-ReLU L entry, not a perturbation of X before ReLU",
            "original_cell_value":max(i+1-j,0),"patched_cell_value":max(i+1-j,0)+delta,
            "predicted_entries":len(rows),"distinct_predicted_addresses":len(seen),
            "predicted_positive":len(positive),"predicted_negative":len(negative),
            "prediction_sha256_a_b_baseline_patched_ascii":proof.hexdigest(),
            "actual_patched_prefix_checks":len(selected),"actual_positive":observed_plus,"actual_negative":observed_minus,
            "actual_unpatched_prefix_calls":0,"actual_positions_in_frozen_input":selected,"actual_addresses":read_pairs,
            "selection":"evenly spaced source-order midpoints in each analytic sign group; 8+8 on the main batch, no value-dependent sampling",
            "identity":"unnormalized delta * H[a,i] * H[b,j]; independent binary-character Walsh signs",
            "tiny_dense":_tiny_dense_witness(),
            "scope":"All supplied updates have analytic predictions; only the selected subset called patched prefix. No main dense matrix."}
