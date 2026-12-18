"""Historical algorithm excerpt; private artifact loaders and launchers excluded."""
import hashlib, math
import numpy as np
from .base24 import V, T, K

ORDERS = (2441,2442,2443,2444)


SCHEMES = (65537,100003,127031)


SHAPE = (6,256,5)


STEPS, BATCH, LR, ALPHA, SCALE = 4096, 8, .01, .75, 128.


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def basis():
    a = np.array([[.25*(-1)**((i&j).bit_count()) for j in range(16)]
                  for i in (0,1,2,4,8)],dtype="<f4")
    return np.repeat(a[None],6,axis=0)


def ordering(seed):
    if seed not in ORDERS:
        raise ValueError("Unregistered order")
    pairs = np.arange(STEPS*BATCH//2,dtype="<i8")
    if seed!=ORDERS[0]:
        pairs = np.random.Generator(np.random.PCG64(seed)).permutation(pairs)
    order = np.stack((2*pairs,2*pairs+1),axis=1).ravel()
    assert np.array_equal(np.sort(order),np.arange(STEPS*BATCH))
    return order


def name(seed,scheme):
    if seed not in ORDERS or scheme not in (0,*SCHEMES):
        raise ValueError("Unregistered treatment")
    return f"B{seed}_{scheme}" if scheme else f"A{seed}"


def arms(seed):
    k=ORDERS.index(seed)
    choices=(0,*SCHEMES)
    return choices[k:]+choices[:k]


def permutation(tbl,scheme):
    ids=np.arange(V,dtype="<i8")
    if scheme==0:
        return ids
    if scheme not in SCHEMES or math.gcd(scheme,V)!=1:
        raise ValueError("Unregistered step")
    keys=np.frombuffer(tbl.prior,"u1").astype("i4")+256*(tbl.reverse>=0)
    scan=ids*scheme%V
    ordered=scan[np.argsort(keys[scan],kind="stable")]
    k=keys[ordered]
    head=np.flatnonzero(np.r_[True,k[1:]!=k[:-1]])
    tail=np.r_[head[1:]-1,V-1]
    p=np.empty_like(ids)
    p[ordered]=np.roll(ordered,1)
    p[ordered[head]]=ordered[tail]
    assert np.array_equal(np.sort(p),ids) and np.array_equal(keys[p],keys)
    assert np.array_equal(p==ids,np.bincount(keys)[keys]==1)
    return p
