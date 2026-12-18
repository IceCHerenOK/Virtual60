import unittest
from .model24 import kron24, t

class TestStudent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        t.set_num_threads(4)
        t.manual_seed(240201)
    def test_virtual(self):
        from .legacy_contract23 import contract
        h=t.randn(7,80,dtype=t.float64,requires_grad=True)
        m=t.randn(4,10,8,8,dtype=t.float64,requires_grad=True)
        a=kron24(h,m)
        b=contract(1+h.view(-1,10,8),m).flatten(1)
        t.testing.assert_close(a,b,rtol=1e-12,atol=1e-12)
        v=t.randn_like(a)
        da=t.autograd.grad(a,(h,m),v)
        db=t.autograd.grad(b,(h,m),v)
        for av,bv in zip(da,db):
            t.testing.assert_close(av,bv,rtol=1e-10,atol=1e-10)
            self.assertTrue(av.isfinite().all() and av.abs().sum()>0)

if __name__=='__main__':unittest.main()
