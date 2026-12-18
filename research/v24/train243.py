"""Historical algorithm excerpt; private artifact loaders and launchers excluded."""
import hashlib
import numpy as np
import torch as t
from .base24 import V

ARMS = {1000: ('shuffled',), 100: ('adaptive', 'shuffled')}


STEPS = 4096


BATCH = 8


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def perm(s, seed):
    """Output row i reads the entire original row perm(s, seed)[i]."""
    if s not in ARMS:
        raise ValueError('expected scale 100 or 1000')
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([243, s, seed])))
    return rng.permutation(V).astype('<i8', copy=False)


def check_arm(s, arm):
    if arm not in ARMS.get(s, ()):
        raise ValueError(f'not a new V24.3 condition: {s} {arm}')


def flat_indices(codes, device):
    """Number each center in flattened [groups, 256, width] storage."""
    groups = codes.shape[1]
    ids = t.tensor(codes, dtype=t.int32, device=device)
    axis = t.arange(groups, device=device, dtype=t.int32)
    return (ids + axis*256).flatten()
