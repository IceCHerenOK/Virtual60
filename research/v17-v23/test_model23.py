"""Compare gradients with an actual, fully expanded operator of reduced size."""
import functools,unittest
from model23 import *
from runtime23 import operator_stats

def kron_all(parts):
    return functools.reduce(t.kron,[v.contiguous() for v in parts])

def explicit(x,m,diag):
    b,n,d=x.shape
    w=t.stack([kron_all(branch) for branch in m])
    y=t.stack([w@kron_all(row) for row in x])
    mass=y.square().mean(1) if diag else y.mean(1).square()
    z=mass.reshape(b,*([d]*n))
    totals=t.stack([z.moveaxis(j+1,1).reshape(b,d,-1).sum(-1) for j in range(n)],1)
    return d*totals/totals.sum(-1,keepdim=True)-1,w.mean(0)

class Compare(unittest.TestCase):
    def test_derivatives_and_rank(self):
        t.manual_seed(23)
        for n,d,r in ((2,2,1),(3,3,4),(4,2,3)):
            m=t.randn(r,n,d,d,dtype=t.double,requires_grad=True)
            x=t.randn(3,n,d,dtype=t.double,requires_grad=True)
            v=t.randn_like(x)
            for diag in (False,True):
                want,w=explicit(x,m,diag)
                got=contract(x,m,diag)
                t.testing.assert_close(got,want,rtol=1e-11,atol=1e-11)
                for a,b in zip(t.autograd.grad(got,(x,m),v),t.autograd.grad(want,(x,m),v)):
                    t.testing.assert_close(a,b,rtol=1e-9,atol=1e-9)
                s=t.linalg.svdvals(w).detach().numpy()
                stats=operator_stats(m.detach().numpy())
                self.assertAlmostEqual(stats['participation_ratio'],(s@s)**2/(s**4).sum(),places=10)
    def test_zero_and_orthogonal(self):
        g=t.tensor([[1.,0.],[0.,2.],[3.,5.]],requires_grad=True)
        prod=excluded_products(g)
        t.testing.assert_close(prod,t.tensor([[0.,10.],[3.,0.],[0.,0.]]))
        prod.sum().backward()
        t.testing.assert_close(g.grad,t.tensor([[3.,7.],[4.,5.],[1.,2.]]))
        self.assertFalse(t.isfinite(contract(t.ones(1,2,2),t.zeros(1,2,2,2))).any())
    def test_matching_backbones(self):
        models=[]
        for name in NAMES:
            t.manual_seed(99)
            models.append(Net(name))
        for a in models[1:]:
            for k,v in a.named_parameters():
                t.testing.assert_close(v,dict(models[0].named_parameters())[k],atol=0,rtol=0)
        self.assertEqual(len(serialize(models[0])),162944)
        with self.assertRaises(ValueError):load('kron',serialize(models[0])[:-4])

if __name__=='__main__':unittest.main()
