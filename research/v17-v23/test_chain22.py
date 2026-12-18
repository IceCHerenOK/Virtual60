import itertools
from pathlib import Path
import unittest
import numpy as np
from chain22 import parse, emit, DEFAULT_RANKS


def arrays(p, seed, dtype):
    rng = np.random.default_rng(seed)
    return [(rng.standard_normal((p.alphabet, a, b))/np.sqrt(a)).astype(dtype)
            for a, b in zip(p.ranks, p.ranks[1:])]


def explicit(gs):
    # Extend all prefixes simultaneously, including the output axis.
    z = np.ones((1, 1), dtype=np.float64)
    for g in gs:
        z = np.einsum("pi,aij->paj", z, g).reshape(-1, g.shape[2])
    return z.reshape(-1, len(gs[-1]))


class ChainTest(unittest.TestCase):
    def test_explicit(self):
        for a in (2, 3):
            p = parse(emit((1,2,3,2,1,2,3,2,3,2,1), a))
            g = arrays(p, 14, np.float32)
            h = arrays(p, 15, np.float64)
            table = explicit(g)
            self.assertEqual(p.entries, table.size)
            np.testing.assert_allclose([p.at(g, i) for i in range(p.entries)],
                                       table.ravel(), rtol=1e-11, atol=1e-12)
            contexts = list(itertools.product(range(a), repeat=9))
            np.testing.assert_allclose([p.logits(g, c) for c in contexts],
                                       table, rtol=1e-11, atol=1e-12)
            weights = np.random.default_rng(a).dirichlet(np.ones(a), size=9)
            joint = np.prod(weights[np.arange(9), np.array(contexts)], axis=1)
            np.testing.assert_allclose(p.mix(g, weights), joint @ table, atol=1e-12)
            np.testing.assert_allclose(p.inner(g, h), (table*explicit(h)).sum(),
                                       rtol=1e-11, atol=1e-11)
            np.testing.assert_allclose(p.inner(g, g), (table**2).sum(), rtol=1e-11)

    def test_real(self):
        file = Path(__file__).parent/"v22/specs/chain.v60"
        p = parse(file.read_text(encoding="utf-8"))
        self.assertEqual(p.ranks, DEFAULT_RANKS)
        self.assertEqual((p.entries, p.parameters), (2**60, 40960))
        gs = arrays(p, 27, np.float32)
        for i in (0, 1, 63, 64, 2**59, 2**60-1, 0x123456789abcdef):
            ctx = np.array([(i >> (6*j)) & 63 for j in range(9,0,-1)], dtype=np.uint8)
            row = p.logits(gs, ctx)
            self.assertEqual(row.dtype, np.float64)
            self.assertAlmostEqual(p.at(gs, np.uint64(i)), row[i%64])
            np.testing.assert_allclose(p.mix(gs, np.eye(64)[ctx]), row, atol=1e-13)
        ones = [np.zeros_like(g) for g in gs]
        for g in ones:
            g[:, 0, 0] = 1
        self.assertEqual(p.inner(ones, ones), float(2**60))
        for g in ones:
            g[:,0,0] = 1e4
        self.assertAlmostEqual(p.inner(ones, ones) / (2**60 * 1e80), 1.0)

    def test_invalid(self):
        s = emit()
        for bad in (None, "", s + s, s + "__import__('os')", " "*4097, s.replace("0..9", "9..0"),
                    s.replace("digit_be", "digit_le"), s.replace("64", "65"),
                    s.replace("[1,", "[2,"), s.replace("12,", "0,")):
            with self.assertRaises(ValueError):
                parse(bad)
        p = parse(s)
        gs = arrays(p, 2, np.float32)
        for v in (-1, 2**60, True, 0.1, np.uint64(2**63)):
            with self.assertRaises(ValueError):
                p.at(gs, v)
        for seq in ([0]*8, [0]*10, [False]*9, [64]*9, [-1]*9):
            with self.assertRaises(ValueError):
                p.logits(gs, seq)
        for bad in (gs[:-1], [gs[0].astype("f2")]+gs[1:], gs[::-1]):
            with self.assertRaises(ValueError):
                p.inner(gs, bad)
        for bad in (np.ones((8,64)), np.zeros((9,64)), np.full((9,64), np.nan),
                    np.tile([-1, 2]+[0]*62, (9,1))):
            with self.assertRaises(ValueError):
                p.mix(gs, bad)


if __name__ == "__main__":
    unittest.main()
