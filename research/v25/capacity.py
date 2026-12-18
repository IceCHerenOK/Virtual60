"""Historical algorithm excerpt; private artifact loaders and launchers excluded."""
import functools, itertools, math
import numpy as np

def exact_minor(block):
    # All finite binary16 entries are integer multiples of 2**-24.
    # Python integers preserve both tiny entries and the determinant exactly.
    scaled = np.ldexp(block.reshape(4,64).astype("float64"),24)
    assert np.isfinite(scaled).all() and (scaled == np.rint(scaled)).all()
    for cols in itertools.combinations(range(64),4):
        a = [[int(row[i]) for i in cols] for row in scaled]
        det = 0
        for perm in itertools.permutations(range(4)):
            inversions = sum(perm[i]>perm[j] for i,j in itertools.combinations(range(4),2))
            det += (-1)**inversions * math.prod(a[i][perm[i]] for i in range(4))
        if det:
            return dict(columns=list(cols), scaled_det=str(det))
    raise AssertionError("This mode requires a different rank proof")


def product(tensors):
    return functools.reduce(np.kron,tensors)


def dense(m, x):
    matrix = sum(product(term) for term in m)/len(m)
    y = (matrix @ product(x)).reshape([x.shape[1]]*len(x))
    power = y*y
    normalized = [x.shape[1]*power.sum(axis=tuple(j for j in range(len(x)) if j!=i))
                  /power.sum()-1 for i in range(len(x))]
    return matrix,np.stack(normalized)


def factorized(m, x):
    # Gram contraction using all four cross-terms on every other axis.
    v = np.einsum("rdij,dj->dri",m,x)
    gram = v @ v.transpose(0,2,1)
    result = []
    for i, current in enumerate(v):
        other = np.prod(np.delete(gram,i,axis=0),axis=0)
        z = (current*(other@current)).sum(axis=0)
        result.append(x.shape[1]*z/z.sum()-1)
    return np.stack(result)


def miniature():
    rng = np.random.default_rng(600247)
    m = rng.normal(size=(4,4,2,2))
    x = 1+.5*np.tanh(rng.normal(size=(4,2)))
    mat, raw = dense(m,x)
    fact = factorized(m,x)
    assert np.allclose(raw,fact,rtol=1e-9,atol=1e-9)
    jacobian, errors = [],[]
    for idx in np.ndindex(*m.shape):
        # For a single coefficient, the formal matrix is affine.
        pert = m.copy()
        pert[idx] += 1
        jacobian.append((dense(pert,x)[0]-mat).ravel())
        pert = m.astype("complex128")
        pert[idx] += 1j*1e-24
        reference = dense(pert,x)[1].imag/1e-24
        observed = factorized(pert,x).imag/1e-24
        errors.append(float(np.max(abs(observed-reference))))
        assert np.allclose(reference,observed,rtol=1e-9,atol=1e-9)
    jacobian = np.stack(jacobian,axis=1)
    sv = np.linalg.svd(jacobian,compute_uv=False)
    threshold = 1e-10*sv[0]
    rank = int(sum(sv>threshold))
    assert rank == 4*(1+4*3) == 52
    return dict(shape=list(mat.shape), scalar_count=m.size, rank=rank, tolerance=1e-9,
                max_output_error=float(np.max(abs(fact-raw))), derivative_count=raw.size*m.size,
                max_derivative_error=max(errors), sv_cutoff=float(threshold),
                last_kept=float(sv[rank-1]), first_removed=float(sv[rank]))
