import functools
from pathlib import Path
import unittest
import numpy as np
from lang23 import parse, emit


def kron(seq):
    return functools.reduce(np.kron,seq)


def dense(m):
    return np.mean([kron(term.astype(float)) for term in m],axis=0)


class Tests(unittest.TestCase):
    def check_small(self, p, m, x, other):
        w = dense(m)
        y = w @ kron(x.astype(float))
        v = p.apply(m,x)
        self.assertEqual(v.dtype,np.float64)
        self.assertEqual(v.shape,(p.r,p.n,p.d))
        for r in range(p.r):
            for i in range(p.n):
                np.testing.assert_allclose(v[r,i],m[r,i].astype(float)@x[i].astype(float),atol=1e-12)
        np.testing.assert_allclose([p.at(m,a) for a in range(p.entries)],w.ravel(),atol=1e-12)
        np.testing.assert_allclose([p.y_at(v,j) for j in range(p.rows)],y,atol=1e-12)
        np.testing.assert_allclose(p.inner(m,other),np.sum(w*dense(other)),atol=1e-12)
        np.testing.assert_allclose(p.norm2(v),y@y,rtol=1e-12)
        weights = (y*y).reshape((p.d,)*p.n)
        ref = [p.d*np.moveaxis(weights,i,0).reshape(p.d,-1).sum(axis=1)/(y@y)-1
               for i in range(p.n)]
        np.testing.assert_allclose(p.pool(v),ref,atol=1e-12,rtol=1e-12)

    def test_explicit(self):
        rng = np.random.default_rng(23)
        for n,d,r in ((2,2,1),(3,3,4),(4,2,8)):
            p = parse(emit(n,d,r))
            shape = (r,n,d,d)
            m = rng.normal(size=shape).astype("f")
            x = rng.normal(size=(n,d)).astype("f")
            self.check_small(p,m,x,rng.normal(size=shape))
            np.testing.assert_allclose(p.inner(m,-m),(-1)**n*p.inner(m,m))

    def test_zero_gram(self):
        p = parse(emit(2,2,2))
        # Orthogonal first vectors, yet cross terms contribute to axis 0.
        v = np.array([[[1,1],[1,0]],[[1,-1],[1,0]]],dtype=float)
        m = np.zeros((2,2,2,2))
        m[:,:,:,0] = v
        self.check_small(p,m,np.ones((2,2)),m)
        np.testing.assert_allclose(p.pool(v),[[1,-1],[1,-1]])
        for factor in (1e-150,1e150):
            np.testing.assert_allclose(p.pool(v*factor),p.pool(v))
        v[1,0] = -v[0,0]
        self.assertEqual(p.norm2(v),0)
        with self.assertRaises(ValueError):
            p.pool(v)
        with self.assertRaises(ValueError):
            p.pool(np.zeros_like(v))

    def test_full(self):
        p = parse((Path(__file__).parent/"v23/specs/kron.v60").read_text(encoding="utf8"))
        self.assertEqual(p.entries,2**60)
        m = np.tile(np.eye(8),(4,10,1,1))
        v = p.apply(m,np.ones((10,8)))
        self.assertEqual(p.norm2(v),2**30)
        self.assertEqual(p.inner(m,m),2**30)
        self.assertEqual(p.at(m,0),1)
        self.assertEqual(p.at(m,np.uint64(2**60-1)),1)
        self.assertEqual(p.at(m,2**60-2),0)
        self.assertEqual(p.y_at(v,2**30-1),1)
        np.testing.assert_array_equal(p.pool(v),np.zeros((10,8)))
        m[:,0] = 0
        m[:,0,5,3] = -2
        self.assertEqual(p.at(m,(5<<57)+(3<<27)),-2)
        self.assertEqual(p.at(m,(3<<57)+(5<<27)),0)
        self.assertEqual(p.y_at(p.apply(m,np.ones((10,8))),5<<27),-2)

    def test_invalid(self):
        s = emit()
        for bad in (None,"",s+s," "*4097,s+"print(1)",s.replace("d 8","d 9"),
                    s.replace("n 10","n 1"),s.replace("r 4","r 0"),
                    s.replace("digit_be","digit_le"),s.replace(" / r",""),
                    s.replace("^2","^3"),s.replace("W @ X","X @ W")):
            with self.assertRaises(ValueError):
                parse(bad)
        p = parse(s)
        m = np.ones((4,10,8,8))
        for bad in (-1,2**60,True,0.5):
            with self.assertRaises(ValueError):
                p.at(m,bad)
        with self.assertRaises(ValueError):
            p.y_at(m[:,:,:,0],2**30)
        for bad in (np.zeros((8,10)),np.full((10,8),np.inf),np.ones((10,8),complex)):
            with self.assertRaises(ValueError):
                p.apply(m,bad)
        with self.assertRaises(ValueError):
            p.inner(m,m[:2])


if __name__ == "__main__":
    unittest.main()
