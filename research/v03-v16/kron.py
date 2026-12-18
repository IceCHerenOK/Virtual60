import numpy as np
from functools import reduce
rng=np.random.default_rng(42)
A=rng.normal(size=(30,2,2))
x=rng.normal(size=(30,2))
x/=np.linalg.norm(x,axis=1,keepdims=True)
y=(A@x[:,:,None])[:,:,0]
def kron(z): return reduce(np.kron,z)
def at(v,i): return np.prod([q[(i>>(len(v)-1-j))&1] for j,q in enumerate(v)])
n=10
err=np.max(np.abs(kron(A[:n])@kron(x[:n])-kron(y[:n])))
print('small max abs error',err)
assert err<1e-10
# Independent split into two explicit 32768-element half-rows.
u,v=kron(x[:15]),kron(x[15:])
errors=[]
for i in [0,2**30-1,*rng.integers(2**30,size=32)]:
    rows=A[np.arange(30),(i>>np.arange(29,-1,-1))&1,:]
    ref=(kron(rows[:15])@u)*(kron(rows[15:])@v)
    errors.append(abs(ref-at(y,i)))
    assert np.isclose(ref,at(y,i),rtol=1e-8,atol=1e-15)
print('entries',2**60,'matrix bytes',A.nbytes,'input/output bytes',x.nbytes+y.nbytes,'34 rows max abs error',max(errors))
