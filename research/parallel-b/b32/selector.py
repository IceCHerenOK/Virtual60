"""Historical B3.2 adaptive selection; caller supplies the compact decoder."""
import numpy as np

ORDER=('b4','rvq','sign')


MAGICS={'b4':b'B4D0','rvq':b'RVQ0','sign':b'SGN1'}


def kind(blob):
    for name in ORDER:
        if type(blob) is bytes and len(blob)==10784 and blob[:4]==MAGICS[name]:
            return name
    raise ValueError('unsupported compact format or length')


def choose(W, candidates, *, decode):
    """Pick from three equal-size wires using historical post-decode EW and tie order."""
    if set(candidates)!=set(ORDER) or W.shape!=(1024,64) or not np.isfinite(W).all():
        raise ValueError('bad candidate set or target')
    mag=np.einsum('ij,ij->',W,W,dtype=np.float64,optimize=False)
    if not mag>0: raise ValueError('zero target energy')
    ew={}
    for name in ORDER:
        if kind(candidates[name])!=name: raise ValueError('format mislabeled')
        decoded = np.asarray(decode(candidates[name]))
        if decoded.shape != W.shape or decoded.dtype.kind not in "iuf" or not np.isfinite(decoded).all():
            raise ValueError("invalid decoded matrix")
        error=decoded-W
        ew[name]=float(np.einsum('ij,ij->',error,error,dtype=np.float64,optimize=False)/mag)
    best=min(ORDER,key=ew.__getitem__)
    return best,candidates[best],ew
