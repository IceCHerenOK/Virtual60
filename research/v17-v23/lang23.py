"""NumPy CPU interpreter for a sum of Kronecker operators on a product input."""
from dataclasses import dataclass
from numbers import Integral
import math
import re
import numpy as np


_RULES = """X = kron(i=0..n-1,x[i]);
W = sum(j=0..r-1,kron(i=0..n-1,M[j,i])) / r;
Y = W @ X;
Z[i,k] = d * sum(a:digit_be(a,i)=k,Y[a]^2) / sum(a,Y[a]^2) - 1;
"""
_TOKEN = re.compile(r"[A-Za-z_]+|[0-9]+|\.\.|[][(),;=:@*/^-]|[ \t\r\n]+")


def _tokens(source):
    if not isinstance(source, str) or not 1 <= len(source) <= 4096:
        raise ValueError("expected 1..4096 characters")
    words = []
    pos = 0
    while pos < len(source):
        m = _TOKEN.match(source, pos)
        if m is None:
            raise ValueError(f"bad token at {pos}")
        if not m[0].isspace():
            words.append(m[0])
        pos = m.end()
    return words


def _integer(x, lo, hi, label):
    if isinstance(x, bool) or not isinstance(x, Integral) or not lo <= int(x) <= hi:
        raise ValueError(f"expected integer {label} in [{lo}, {hi}]")
    return int(x)


def _array(x, shape):
    a = np.asarray(x)
    if a.shape != shape or a.dtype.kind not in "iuf":
        raise ValueError(f"expected real array {shape}")
    a = a.astype(np.float64, copy=False)
    if not np.isfinite(a).all():
        raise ValueError("expected finite values")
    return a


def emit(n=10, d=8, r=4):
    p = Plan(n,d,r)
    return f"n {p.n}; d {p.d}; r {p.r};\n" + _RULES


def parse(source):
    words = _tokens(source)
    if len(words) < 9 or any(not re.fullmatch(r"[1-9][0-9]?", words[i]) for i in (1,4,7)):
        raise ValueError("expected n, d and r declarations")
    args = [int(words[i]) for i in (1,4,7)]
    if words != _tokens(emit(*args)):
        raise ValueError("unsupported Kronecker expression")
    return Plan(*args)


def _sum(a):
    return math.fsum(a.ravel())


@dataclass(frozen=True)
class Plan:
    n: int = 10
    d: int = 8
    r: int = 4

    def __post_init__(self):
        for name, lo, hi in (("n",2,10), ("d",2,8), ("r",1,8)):
            object.__setattr__(self, name, _integer(getattr(self,name),lo,hi,name))

    @property
    def rows(self):
        return self.d ** self.n

    @property
    def entries(self):
        return self.rows ** 2

    def _digits(self, row):
        j = _integer(row,0,self.rows-1,"row")
        digits = np.empty(self.n, dtype=np.intp)
        for i in range(self.n-1,-1,-1):
            j, digits[i] = divmod(j,self.d)
        return digits

    def _op(self, m):
        return _array(m,(self.r,self.n,self.d,self.d))

    def _vectors(self, v):
        return _array(v,(self.r,self.n,self.d))

    def at(self, M, address):
        row,col = divmod(_integer(address,0,self.entries-1,"address"),self.rows)
        values = self._op(M)[:,np.arange(self.n),self._digits(row),self._digits(col)]
        return _sum(values.prod(axis=1)) / self.r

    def apply(self, M, x):
        return np.einsum("rnki,ni->rnk",self._op(M),_array(x,(self.n,self.d)))

    def y_at(self, V, row):
        selected = self._vectors(V)[:,np.arange(self.n),self._digits(row)]
        return _sum(selected.prod(axis=1)) / self.r

    def inner(self, M, N):
        grams = np.einsum("rnik,snik->nrs",self._op(M),self._op(N))
        return _sum(grams.prod(axis=0)) / (self.r**2)

    def norm2(self, V):
        v = self._vectors(V)
        grams = np.einsum("rnk,snk->nrs",v,v)
        return _sum(grams.prod(axis=0)) / (self.r**2)

    def pool(self, V):
        v = self._vectors(V)
        # One common scale at each axis cancels from the normalized result.
        scale = np.max(np.abs(v),axis=(0,2))
        if (scale == 0).any():
            raise ValueError("zero norm")
        v = v / scale[None,:,None]
        grams = np.einsum("rnk,snk->nrs",v,v)
        prefix = np.ones((self.n+1,self.r,self.r), dtype=np.float64)
        np.cumprod(grams,axis=0,out=prefix[1:])
        total = _sum(prefix[-1])
        # Exact cancellation or a denominator unresolved at FP64 precision.
        if total <= 32*np.finfo(float).eps*_sum(abs(prefix[-1])):
            raise ValueError("zero or numerically unresolved norm")
        out = np.empty((self.n,self.d),dtype=np.float64)
        suffix = np.ones_like(prefix[0])
        for i in reversed(range(self.n)):
            others = prefix[i] * suffix
            for k in range(self.d):
                column = v[:,i,k]
                mass = _sum(others * np.outer(column,column))
                out[i,k] = self.d * mass / total - 1
            suffix *= grams[i]
        return out
