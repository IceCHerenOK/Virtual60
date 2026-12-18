"""Synthetic controls for V24.4. No source data or training artifacts needed."""
import json
import unittest
import numpy as np

from . import stats244 as st


def fixture(a=3.75, b=3.875, c=4.0):
    def make(x, y, z):
        data = {"C": np.full(16, z, dtype=float)}
        for i in st.ORDERS:
            data[f"A{i}"] = np.full(16, x, dtype=float)
            for j in st.SCHEMES:
                data[f"B{i}_{j}"] = np.full(16, y, dtype=float)
        return data
    return make(a,b,c), make(.5,.375,.25)


class Analysis(unittest.TestCase):
    def test_constant_contrasts(self):
        # All draws have the same analytical result, including after deletion.
        bpt, acc = fixture()
        result = st.analyze(bpt,acc)
        json.dumps(result,allow_nan=False)
        self.assertTrue(result["win"])
        self.assertEqual(result["design"]["baseline_checkpoints"],1)
        self.assertEqual(result["design"]["replicates"],50_000)
        for name, value in (("C",4.),("A2441",3.75),("B2441_65537",3.875)):
            self.assertEqual(result["bpt"]["runs"][name]["mean"],value)
        for metric, sign in (("bpt",-1),("acc",1)):
            for key, effect in (("A-B",.125),("A-C",.25),("B-C",.125)):
                row = result[metric]["contrasts"][key]
                expected = sign*effect
                level = .975 if metric=="bpt" and key!="B-C" else .95
                self.assertEqual(row["ci"],{"level":level,"low":expected,"high":expected})
                self.assertEqual(row["by_book"],[expected]*16)
                self.assertEqual(row["leave_one_out"]["book"],[expected]*16)
                for lang in ("ru","en"):
                    self.assertEqual(row[lang],expected)
                    self.assertEqual(row[lang+"_ci"]["level"],.95)
                self.assertEqual(len(row["leave_one_out"]["order"]),4)
                self.assertEqual(len(row["leave_one_out"]["scheme"]),0 if key=="A-C" else 3)

    def test_crossed_sampling(self):
        # Verify the optimized contraction by explicitly indexing crossed
        # draws. The order x scheme interaction exposes unpaired resampling.
        rng = np.random.default_rng(42)
        a = rng.normal(size=(4,16))
        b = rng.normal(size=(4,3,16))
        c = rng.normal(size=16)
        draws = st._draws()
        expected_rng = np.random.Generator(np.random.PCG64(2442026))
        raw = [expected_rng.integers(0,n,size=(50000,n)) for n in (8,8,4,3)]
        keep = [0,1,7,1024,49999]
        actual = st._replicates(a,b,c,tuple(x[keep] for x in draws))
        for col, idx in enumerate(keep):
            ru,en,order,scheme = [x[idx] for x in raw]
            for axis,books in enumerate((np.r_[ru,en+8],ru,en+8)):
                ma = a[np.ix_(order,books)].mean()
                mb = b[np.ix_(order,scheme,books)].mean()
                mc = c[books].mean()
                np.testing.assert_allclose(actual[:,axis,col],[ma-mb,ma-mc,mb-mc],atol=1e-14)

    def test_influence(self):
        bpt,acc = fixture(4.,4.,4.)
        bpt["A2441"][0] += 8
        bpt["B2441_65537"][8] += 24
        rows = st.analyze(bpt,acc)["bpt"]["contrasts"]
        row = rows["A-B"]
        self.assertAlmostEqual(row["ru"],.25)
        self.assertAlmostEqual(row["en"],-.25)
        self.assertAlmostEqual(row["mean"],0.)
        drop = row["leave_one_out"]
        self.assertAlmostEqual(drop["book"][0],-.125)
        self.assertAlmostEqual(drop["book"][8],.125)
        self.assertAlmostEqual(drop["book"][1],(2/7-.25)/2)
        self.assertAlmostEqual(drop["scheme"]["65537"],.125)
        self.assertAlmostEqual(drop["scheme"]["100003"],-.0625)
        self.assertAlmostEqual(rows["A-C"]["leave_one_out"]["order"]["2441"],0.)
        self.assertAlmostEqual(rows["A-C"]["leave_one_out"]["order"]["2442"],1/6)

    def test_joint_rule(self):
        # One strong contrast cannot compensate for a weak one.
        for b,c in ((4.03125,5.),(5.,4.03125)):
            self.assertFalse(st.analyze(*fixture(4.,b,c))["win"])
        # Neither a zero language effect nor a confidence bound of zero passes.
        bpt,acc = fixture(3.,4.,4.)
        for i in st.ORDERS:
            bpt[f"A{i}"][8:] = 4.
        result = st.analyze(bpt,acc)
        self.assertLess(result["bpt"]["contrasts"]["A-C"]["ci"]["high"],0)
        self.assertFalse(result["win"])
        bpt,acc = fixture(4.,4.,4.)
        bpt["A2441"][:] = 3.
        result = st.analyze(bpt,acc)
        self.assertEqual(result["bpt"]["contrasts"]["A-C"]["ci"]["high"],0.)
        self.assertFalse(result["win"])

    def test_invalid(self):
        for key in ("C","A2441","B2444_127031"):
            bpt,acc = fixture()
            del bpt[key]
            with self.assertRaises(ValueError):
                st.analyze(bpt,acc)
        for metric, bad in ((0,np.zeros(15)),(1,np.zeros((16,1))),
                            (0,np.full(16,np.inf)),(1,np.full(16,np.nan)),
                            (1,np.full(16,1.1)),(0,np.full(16,-1.)),
                            (1,np.full(16,"0.5"))):
            inputs = fixture()
            inputs[metric]["C"] = bad
            with self.assertRaises(ValueError):
                st.analyze(*inputs)
        bpt,acc = fixture()
        acc["unexpected"] = np.zeros(16)
        with self.assertRaises(ValueError):
            st.analyze(bpt,acc)


if __name__=="__main__":
    unittest.main()
