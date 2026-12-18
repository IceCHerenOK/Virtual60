"""Historical algorithm excerpt; private artifact loaders and launchers excluded."""
import math
import numpy as np
import torch as t
from .core244 import STEPS, BATCH, basis

ORDERS=(2451,2452,2453,2454)


RANDOM=(24501,24502,24503)


KINDS=("C","G","W","R","J")


ARMS=("G","W",*RANDOM[:1],"J",*RANDOM[1:])


U_SHAPE=(6,5,16)


FULL=(6,256,16)


ULR=.001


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
    if seed not in ORDERS or arm not in ARMS:
        raise ValueError("Unregistered combination")
    return f"R{seed}_{arm}" if arm in RANDOM else f"{arm}{seed}"


def kind(arm):
    if arm not in ARMS and arm!="C":
        raise ValueError("Bad arm")
    return "R" if arm in RANDOM else arm


def checked_basis(u):
    v=np.asarray(u,dtype="<f2")
    if v.shape!=U_SHAPE or not np.isfinite(v).all():
        raise ValueError("Invalid direction array")
    x=v.astype("f8")
    if np.max(np.abs(x@x.transpose(0,2,1)-np.eye(5)))>.002:
        raise ValueError("Directions not orthonormal")
    return np.ascontiguousarray(v)


def random_basis(seed):
    if seed not in RANDOM:
        raise ValueError("Unregistered random basis")
    values=np.random.Generator(np.random.PCG64(seed)).standard_normal((6,16,5))
    q,r=np.linalg.qr(values)
    sign=np.where(np.diagonal(r,axis1=-2,axis2=-1)<0,-1.,1.)
    return checked_basis(q.transpose(0,2,1)*sign[:,:,None])


def gradient_basis(g):
    g=np.asarray(g,dtype="f8")
    if g.shape!=FULL or not np.isfinite(g).all():
        raise ValueError("Invalid accumulated gradient")
    _,s,vt=np.linalg.svd(g,full_matrices=False)
    if np.any(s[:,4]<=0):
        raise ValueError("Insufficient independent directions")
    u=vt[:,:5,:]
    j=np.abs(u).argmax(-1,keepdims=True)
    u=u*np.where(np.take_along_axis(u,j,axis=-1)<0,-1.,1.)
    return checked_basis(u),s


def options(g):
    out={"W":checked_basis(basis()),"G":gradient_basis(g)[0]}
    out.update({s:random_basis(s) for s in RANDOM})
    out["J"]=out["W"]
    return out


def projection(u):
    q=np.linalg.qr(np.asarray(u,dtype="f8").transpose(0,2,1))[0]
    return q@q.transpose(0,2,1)


def capture(g,u):
    x=np.asarray(g,dtype="f8")
    total=(x*x).sum((1,2))
    projected=x@projection(u)
    energy=(projected*projected).sum((1,2))
    assert np.all(total>0)
    return dict(pooled=float(energy.sum()/total.sum()),blocks=(energy/total).tolist())


@t.no_grad()
def retract(u):
    # Three Newton-Schulz steps for the polar factor with orthonormal rows.
    for _ in range(3):
        u.copy_(1.5*u-.5*t.bmm(t.bmm(u,u.transpose(1,2)),u))
