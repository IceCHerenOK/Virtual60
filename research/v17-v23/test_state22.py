import itertools
from pathlib import Path
import unittest
import numpy as np
import chain22
import state22


def sample(a, seed, dtype):
    v = np.random.default_rng(seed).standard_normal((10, a, a))
    v[2:9] /= np.sqrt(a)
    return v.ravel().astype(dtype)


def homogeneous(flat, a):
    v = flat.astype("d").reshape(10, a, a)
    u, g = v[:2]
    first = np.ones((a, 1, a+1))
    first[:, 0, :a] = u
    cores = [first]
    for mat in [np.eye(a), *v[2:9]]:
        block = np.zeros((a, a+1, a+1))
        block[:, -1, -1] = 1
        block[:, -1, :a] = u
        block[:, :a, :a] = mat[None] * g[:, None, :]
        cores.append(block)
    last = np.zeros((a, a+1, 1))
    last[:, :a, 0] = v[-1]
    return cores + [last]


def explicit(cores):
    z = np.ones((1, 1), dtype=np.float64)
    for g in cores:
        z = np.einsum("pi,aij->paj", z, g).reshape(-1, g.shape[2])
    return z.reshape(-1, len(cores[-1]))


class State(unittest.TestCase):
    def test_explicit(self):
        for a in (2, 3):
            p = state22.parse(state22.emit(a))
            x, y = sample(a, 1, "f"), sample(a, 2, "d")
            contexts = np.array(list(itertools.product(range(a), repeat=9)))
            table = explicit(homogeneous(x, a))
            np.testing.assert_allclose([p.at(x, i) for i in range(p.entries)],
                                       table.ravel(), atol=1e-11, rtol=1e-11)
            np.testing.assert_allclose([p.logits(x, ctx) for ctx in contexts],
                                       table, atol=1e-11, rtol=1e-11)
            probs = np.random.default_rng(a).dirichlet(np.ones(a), size=9)
            weights = np.prod(probs[np.arange(9), contexts], axis=1)
            np.testing.assert_allclose(p.mix(x, probs), weights @ table, atol=1e-11)
            np.testing.assert_allclose(p.inner(x, y), (table * explicit(homogeneous(y, a))).sum(),
                                       rtol=1e-11)

    def test_full(self):
        p = state22.parse((Path(__file__).parent/"v22/specs/state.v60").read_text(encoding="utf8"))
        self.assertEqual((p.entries, p.parameters), (2**60, 40960))
        q = chain22.parse(chain22.emit((1,) + (65,)*9 + (1,)))
        x, y = sample(64, 13, "f"), sample(64, 14, "d")
        a, b = homogeneous(x, 64), homogeneous(y, 64)
        for i in (0, 63, 64, 12345678901234567, 2**60-1):
            self.assertAlmostEqual(p.at(x, np.uint64(i)), q.at(a, i))
        ctx = np.arange(9)
        np.testing.assert_allclose(p.logits(x, ctx), q.logits(a, ctx), atol=1e-11)
        for probs in (np.eye(64)[ctx], np.random.default_rng(16).dirichlet(np.ones(64), size=9)):
            np.testing.assert_allclose(p.mix(x, probs), q.mix(a, probs), atol=1e-11)
        for z, c in ((x, a), (y, b)):
            np.testing.assert_allclose(p.inner(x, z), q.inner(a, c), rtol=1e-11)

    def test_invalid(self):
        s = state22.emit()
        for bad in (None, "", s + s, " "*4097, s+"print(1)", s.replace("@", "*"),
                    s.replace("2..8", "2..9"), s.replace("64", "65")):
            with self.assertRaises(ValueError):
                state22.parse(bad)
        p = state22.parse(s)
        x = sample(64, 3, "d")
        for bad in (x[::-1], x[:-1], x.astype("f2"), x[None]):
            with self.assertRaises(ValueError):
                p.at(bad, 0)
        for bad in (-1, 2**60, True):
            with self.assertRaises(ValueError):
                p.at(x, bad)
        for bad in ([2]*8, [-1]*9, [64]*9):
            with self.assertRaises(ValueError):
                p.logits(x, bad)
        for bad in (np.ones((8, 64)), np.zeros((9, 64)), np.full((9, 64), np.inf)):
            with self.assertRaises(ValueError):
                p.mix(x, bad)


if __name__ == "__main__":
    unittest.main()
