import json
import unittest

import numpy as np
from . import stats245 as s


def fixture(**arms):
    return {k: np.full(16, arms.get(k[0], .5), dtype=float) for k in s.KEYS}


class StatsTest(unittest.TestCase):
    def test_primary(self):
        result = s.analyze(fixture(G=.25, C=.125), fixture(G=0))
        json.dumps(result, allow_nan=False)
        self.assertTrue(result["win"])
        for metric in ("bpt", "acc"):
            rows = result[metric]["contrasts"]
            self.assertEqual(list(rows), "G-W G-R G-C W-C R-C J-C J-W J-R J-G".split())
            for key, row in rows.items():
                primary = metric == "bpt" and key in ("G-W", "G-R")
                self.assertEqual("passes" in row, primary)
                self.assertEqual(row["ci"]["level"], .975 if primary else .95)
                self.assertEqual(row["ru_ci"]["level"], .95)
        self.assertEqual(result["bpt"]["contrasts"]["G-C"]["mean"], .125)
        self.assertEqual(len(result["acc"]["runs"]), 25)

    def test_nonwins(self):
        for case in (fixture(G=.25, W=.25), fixture(G=.25, R=.25), fixture(G=.495)):
            self.assertFalse(s.analyze(case, fixture())["win"])
        case = fixture(G=.25)
        for i in s.ORDERS:
            case[f"G{i}"][8:] = .5
        row = s.analyze(case, fixture())["bpt"]["contrasts"]["G-W"]
        self.assertLess(row["ci"]["high"], 0)
        self.assertFalse(row["passes"])
        case = fixture()
        case["G2451"][:] = .25
        row = s.analyze(case, fixture())["bpt"]["contrasts"]["G-R"]
        self.assertEqual(row["ci"]["high"], 0)
        self.assertFalse(row["passes"])

    def test_sensitivity(self):
        case = fixture()
        case["G2451"][0] += 8
        case["R2451_24501"][8] += 24
        rows = s.analyze(case, fixture())["bpt"]["contrasts"]
        loo = rows["G-R"]["leave_one_out"]
        self.assertEqual(loo["book"][0], -.125)
        self.assertEqual(loo["book"][8], .125)
        self.assertAlmostEqual(loo["book"][1], (2/7-.25)/2)
        self.assertEqual(loo["scheme"], {"24501": .125, "24502": -.0625, "24503": -.0625})
        self.assertEqual(rows["G-C"]["leave_one_out"]["scheme"], {})
        self.assertEqual(rows["G-C"]["leave_one_out"]["order"]["2451"], 0)
        self.assertAlmostEqual(rows["G-C"]["leave_one_out"]["order"]["2452"], 1/6)

    def test_literal_draws(self):
        rng = np.random.default_rng(42)
        data = {k: rng.random(16) for k in s.KEYS}
        rng = np.random.Generator(np.random.PCG64(2452026))
        ru, en, orders, seeds = [rng.integers(n, size=(50000, n)) for n in (8,8,4,3)]
        actual = s._replicates(s._groups(data), s._draws())
        for t in (0, 1, 1023, 1024, 49999):
            ids = np.r_[ru[t], en[t]+8]
            m = {k: np.mean([data[f"{k}{i+2451}"][ids] for i in orders[t]], 0) for k in "GWJ"}
            m["C"] = data["C"][ids]
            m["R"] = np.mean([data[f"R{i+2451}_{j+24501}"][ids]
                              for i in orders[t] for j in seeds[t]], 0)
            for p, (a, _, b) in enumerate(s.PAIRS):
                d = m[a]-m[b]
                np.testing.assert_allclose(actual[p,:,t], [d.mean(), d[:8].mean(), d[8:].mean()], atol=1e-14)
        self.assertEqual(s._interval(np.arange(81), True)["low"], 1.)

    def test_invalid(self):
        missing = fixture()
        missing.pop("R2454_24503")
        for bad in (missing, dict(fixture(), other=np.ones(16)), None):
            with self.assertRaises(ValueError):
                s.analyze(bad, fixture())
        for bad in (np.zeros((16,1)), np.zeros(15), ["1"]*16, [np.inf]*16, [np.nan]*16, [-1]*16, [1.01]*16):
            with self.assertRaises(ValueError):
                s.analyze(fixture(), dict(fixture(), C=bad))


if __name__ == "__main__":
    unittest.main()
