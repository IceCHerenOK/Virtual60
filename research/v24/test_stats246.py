import json
import unittest
import numpy as np
from . import stats246 as s


def fixture():
    # EN has much more mass. One RU book has three times its peers' mass.
    c = np.zeros((32,4),int)
    c[:16,0] = 4
    c[0,0] = 12
    c[16:,0] = 400
    c[:,1] = 100
    c[:1,2] = 8
    c[16:,2] = 8
    c[:,3] = 8192-c.sum(1)
    b = {k:c*2. for k in s.KEYS}
    a = {k:c//2 for k in s.KEYS}
    b["P2461"][0,0] += 144
    b["P2461"][16:,0] += 400
    b["F2462"][:,0] += c[:,0]*.125
    b["T2463"][:,0] += c[:,0]*.25
    b["J2464"][:,0] += c[:,0]*.5
    a["P2461"][0,0] += 3
    a["P2461"][16:,0] -= 200
    return b,a,c


class StatsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = s.analyze(*fixture())

    def test_points(self):
        json.dumps(self.out,allow_nan=False)
        z = self.out["bpt"]["zero"]
        self.assertEqual(len(z["runs"]),21)
        self.assertEqual(z["runs"]["P2461"],dict(ru=4,en=3,mean=3.5))
        self.assertEqual(z["means"]["P"],dict(ru=2.5,en=2.25,mean=2.375))
        rows = z["contrasts"]
        self.assertEqual(rows["P-J"]["mean"],.25)
        self.assertEqual(rows["interaction"]["mean"],.375-.125/4-.25/4+.5/4)
        self.assertAlmostEqual(self.out["acc"]["zero"]["contrasts"]["P-J"]["mean"],(3/72-.5)/8)
        for group,idx in dict(all=[0,1,2,3],rare=[0,1],zero=[0],few=[1],
                              mid=[2],common=[2,3],frequent=[3]).items():
            b,a,c = fixture()
            for metric,data in (("bpt",b),("acc",a)):
                block = self.out[metric][group]
                for label,x in data.items():
                    r,e = [x[sl][:,idx].sum()/c[sl][:,idx].sum() for sl in (slice(16),slice(16,32))]
                    self.assertAlmostEqual(block["runs"][label]["mean"],(r+e)/2)
                for name,row in block["contrasts"].items():
                    main = metric=="bpt" and name in ("P-J","H-J","P-C","H-C")
                    self.assertEqual(row["ci"]["level"],.975 if main else .95)

    def test_deletions(self):
        rows = self.out["bpt"]["zero"]["contrasts"]
        loo = rows["P-C"]["leave_one_out"]
        self.assertAlmostEqual(loo["book"][0],.125)
        self.assertAlmostEqual(loo["book"][1],(144/68+1)/8)
        self.assertAlmostEqual(loo["book"][17],.375)
        self.assertEqual(loo["order"]["2461"],0.)
        self.assertAlmostEqual(loo["order"]["2463"],.5)
        self.assertAlmostEqual(rows["P-J"]["leave_one_out"]["order"]["2461"],-.5/3)

    def test_paired_quantiles(self):
        # Analytical bootstrap with order/book multiplicities from the raw indices.
        rng = np.random.Generator(np.random.PCG64(2462026))
        ru,en,order = [rng.integers(n,size=(50000,n)) for n in (16,16,4)]
        r = (ru==0).sum(1)
        w = [(order==i).mean(1) for i in range(4)]
        p = (144*r/(64+8*r)+1)*.5*w[0]
        for name,x,q in (("P-J",p-.5*w[3],.0125),
                         ("interaction",p-.125*w[1]-.25*w[2]+.5*w[3],.025)):
            ci = self.out["bpt"]["zero"]["contrasts"][name]["ci"]
            np.testing.assert_allclose([ci["low"],ci["high"]],np.quantile(x,[q,1-q]),atol=1e-14)
        for metric in ("bpt","acc"):
            row = self.out[metric]["mid"]
            self.assertEqual(row["valid_replicates"],int((r>0).sum()))
            self.assertFalse(row["eligible"])
            self.assertIsNone(row["contrasts"]["P-J"]["leave_one_out"]["book"][0])
            self.assertTrue(self.out[metric]["all"]["eligible"])

    def test_missing_language(self):
        b,a,c = fixture()
        for x in [c,*b.values(),*a.values()]:
            x[:16,3] += x[:16,2]
            x[:16,2] = 0
        out = s.analyze(b,a,c)
        json.dumps(out,allow_nan=False)
        m = out["bpt"]["mid"]
        self.assertEqual(m["invalid_replicates"],50000)
        self.assertFalse(m["eligible"])
        self.assertEqual(m["means"]["P"],dict(mean=None,ru=None,en=2.))
        self.assertIsNone(m["contrasts"]["P-J"]["ci"]["high"])

    def test_direct_draws(self):
        rng = np.random.default_rng(42)
        x = rng.random((2,21,32))
        c = rng.integers(1,100,32)
        samples = s._bootstrap(x,c,s._draws())
        rng = np.random.Generator(np.random.PCG64(2462026))
        ru,en,order = [rng.integers(n,size=(50000,n)) for n in (16,16,4)]
        for t in (0,1,4095,4096,49999):
            for m in range(2):
                rates = {k:sum(x[m,i,ix].sum()/c[ix].sum() for ix in (ru[t],en[t]+16))/2
                         for i,k in enumerate(s.KEYS)}
                avg = {a:np.mean([rates[f"{a}{2461+j}"] for j in order[t]]) for a in "JFTHP"}
                avg["C"] = rates["C"]
                for i,key in enumerate(s.PAIRS):
                    expected = (avg["P"]-avg["F"]-avg["T"]+avg["J"] if key=="interaction"
                                else avg[key[0]]-avg[key[2]])
                    self.assertAlmostEqual(samples[m,i,t],expected)

    def test_invalid(self):
        b,a,c = fixture()
        for invalid in (c[:-1], c.astype(float), c+1, c[:,::-1]-500):
            with self.assertRaises(ValueError):
                s.analyze(b,a,invalid)
        missing = dict(a)
        del missing["J2461"]
        for invalid in (None,missing,dict(a,extra=c),dict(a,C=c+.5),dict(a,C=c+1)):
            with self.assertRaises(ValueError):
                s.analyze(b,invalid,c)
        for bad in (c[0],np.full(c.shape,np.nan),c*-1,c.astype(str),c+1):
            with self.assertRaises(ValueError):
                s.analyze(dict(b,C=bad),a,c)


if __name__=="__main__":
    unittest.main()
