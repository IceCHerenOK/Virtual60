"""Historical algorithm excerpt; private artifact loaders and launchers excluded."""
import numpy as np
import torch as t
from .core244 import STEPS, BATCH, ALPHA

ORDERS=(2461,2462,2463,2464)


ARMS=("J","F","T","P")


MODES="CJFTPH"


CUTOFF=80


RARE_WEIGHT=2.


COST=.003


def order(seed):
    if seed not in ORDERS:
        raise ValueError("Unregistered order")
    pairs=np.arange(STEPS*BATCH//2,dtype="<i8")
    if seed!=ORDERS[0]:
        pairs=np.random.Generator(np.random.PCG64(seed)).permutation(pairs)
    rows=np.column_stack((2*pairs,2*pairs+1)).reshape(-1)
    assert np.array_equal(np.sort(rows),np.arange(STEPS*BATCH))
    return rows


def arms(seed):
    i=ORDERS.index(seed)
    return ARMS[i:]+ARMS[:i]


def name(seed,arm):
    if arm=="C" and seed==0:
        return "C"
    if seed not in ORDERS or arm not in (*ARMS,"H"):
        raise ValueError("Unregistered combination")
    return f"{arm}{seed}"


def targets(target,indices,prob,rare,arm):
    """Pass the unassigned hard-label weight through the same normalization."""
    if arm not in ARMS:
        raise ValueError("Invalid training arm")
    if arm in ("J","F"):
        return prob,ALPHA
    w=1.+(RARE_WEIGHT-1.)*rare[indices.long()].float()
    r=1.+(RARE_WEIGHT-1.)*rare[target].float()
    soft=prob*ALPHA*w
    denom=soft.sum(1)+(1.-ALPHA*prob.sum(1))*r
    return (soft/denom[:,None]).contiguous(),1.


def shield(pc,pj,rare):
    """Full-vocabulary, FP64 reference. Both inputs must already be probabilities."""
    if pc.dtype!=t.float64 or pj.dtype!=t.float64 or rare.dtype!=t.bool:
        raise ValueError("Use FP64 probabilities and a boolean rare set")
    if pc.ndim!=2 or pc.shape!=pj.shape or rare.shape!=(pc.shape[1],):
        raise ValueError("Bad shapes")
    common=~rare
    c=pc[:,common].sum(1)
    j=pj[:,common].sum(1)
    extra=(pj[:,rare]-pc[:,rare]).clamp_min(0.)
    s=extra.sum(1)
    gain=t.minimum(s,c*(1.-2.**(-COST)))
    a=gain/t.where(s>0,s,t.ones_like(s))
    out=t.empty_like(pc)
    out[:,rare]=pc[:,rare]+a[:,None]*extra
    out[:,common]=pj[:,common]*((c-gain)/j)[:,None]
    if not ((c>0).all() and (j>0).all() and (out>=0).all() and t.isfinite(out).all()
            and (out.sum(1)-1.).abs().max()<1e-10 and (out[:,rare]>=pc[:,rare]).all()):
        raise ArithmeticError("Invalid two-pass distribution")
    return out,dict(c=c,j=j,s=s,gain=gain)
