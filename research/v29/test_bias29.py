import json
import struct
import unittest

import numpy as np

from v28 import scalar28 as s28
from v29 import bias29 as c


def mutate(blob, offset, repl=b"\xff"):
    return blob[:offset] + repl + blob[offset + len(repl):]


class TileTest(unittest.TestCase):
    def test_sizes_and_post_decode_tie_breaks(self):
        x = np.random.default_rng(42).standard_normal(c._s28.TILE_SHAPE)
        used = (10696, 9760, 10696, 9760, 10691, 9988)
        names = ("affine_max", "affine_grid", "symmetric_max", "symmetric_grid", "mixed_max", "mixed_grid")
        for cap in (10697, 10696):
            fit = list(c._tile_candidates(x, cap))
            self.assertEqual(fit, list(c._tile_candidates(x, cap)))
            self.assertEqual(tuple(s.name for s, _ in fit), names)
            self.assertEqual(tuple(s.count for s, _ in fit), (618, 384, 1236, 768, 39, 20))
            for why, (sp, blob) in zip(used, fit, strict=True):
                with self.subTest(cap=cap, mode=sp.name):
                    self.assertEqual(len(blob), cap)
                    self.assertEqual(sp.accounting(cap)["used_bytes"], why)
                    self.assertEqual(blob[why:], bytes(cap - why))
                    meta, dense = c._tile_read(blob, cap)
                    self.assertEqual(meta, sp)
                    self.assertEqual(dense.shape, x.shape)
                    self.assertTrue(np.isfinite(dense).all())

    def test_independent_mixed_layout_and_corruption(self):
        x = np.random.default_rng(41).standard_normal(c._s28.TILE_SHAPE)
        spec, blob = list(c._tile_candidates(x, 10697))[4]
        self.assertEqual(spec.name, "mixed_max")
        self.assertEqual(blob[:32], struct.pack("<4sBBH24x", b"GQ29", 3, 0, 39))
        groups = list(blob[9248:9287])
        self.assertEqual(groups, sorted(set(groups)))
        idx = groups[0]*256
        hb = 9248+5*39
        lo = blob[1056 + idx//8] & 1
        hi = blob[hb] & 1
        levels = (*struct.unpack_from("<2e", blob, 32+4*groups[0]),
                  *struct.unpack_from("<2e", blob, 9248+39))
        a = c._tile_read(blob, 10697)[1]
        b = c._tile_read(mutate(blob, hb, bytes((blob[hb]^1,))), 10697)[1]
        self.assertEqual(a.flat[idx], levels[lo+2*hi])
        self.assertEqual(b.flat[idx], levels[lo+2*(1-hi)])
        np.testing.assert_array_equal(np.flatnonzero(a.reshape(-1) != b.reshape(-1)), [idx])
        for bad in (blob[:-1], blob+b"\x00", mutate(blob, 0), mutate(blob, 4), mutate(blob, 5),
                    mutate(blob, 6), mutate(blob, 8), mutate(blob, 10696),
                    mutate(blob, 9249, blob[9248:9249]), mutate(blob, 9287, b"\x00\x7c")):
            with self.assertRaises(ValueError):
                c._tile_read(bad, 10697)


class AlgebraTest(unittest.TestCase):
    def setUp(self):
        self.w = np.diag([2., 1.])
        self.r = np.array([[1., 2.], [-1., 0.]])
        self.base = self.w - self.r
        self.cal = {"ru": np.array([[1., 0.], [1., 1.]]), "en": np.array([[2., 0.]])}

    def test_weighted_optimum_and_signed_cross(self):
        b = c.fit_constant(self.w, self.base, self.cal)
        np.testing.assert_allclose(b, [2., -50./41], rtol=0., atol=3e-16)
        self.assertGreater(abs(b[1] + 4./3), .05)  # differs from plain token mean
        for test, x in ((False, self.cal), (True, {"ru": np.array([[1., 0.]]),
                                                  "en": np.array([[0., 2.], [0., 3.]])})):
            m = c.centered_moments(self.w, self.base, x, b)
            for lang in c.LANGS:
                X = x[lang]
                y, n = X @ self.r.T, len(X)
                ref = X @ self.w.T
                v = m["by_lang"][lang]
                self.assertEqual(v["n_positions"], n)
                self.assertAlmostEqual(v["energy"], np.square(ref).sum())
                self.assertAlmostEqual(v["centered_sse"], np.square(y-b).sum())
                self.assertAlmostEqual(v["uncentered_sse"], np.square(y).sum())
                self.assertAlmostEqual(v["cross"], 2 * np.sum((y-b)*b))
                self.assertAlmostEqual(v["bias_energy"], n * np.square(b).sum())
                self.assertAlmostEqual(v["identity_error"], 0.)
            if test:
                self.assertGreater(abs(m["cross_macro"]), .05)
                # Fitting the heldout b would leak information and score better.
                new_b = c.fit_constant(self.w, self.base, x)
                self.assertGreater(m["centered_ex_macro"],
                                   c.centered_moments(self.w, self.base, x, new_b)["centered_ex_macro"])
            else:
                self.assertAlmostEqual(m["cross_macro"], 0.)
                self.assertLess(m["by_lang"]["ru"]["cross"], 0.)
                self.assertGreater(m["by_lang"]["en"]["cross"], 0.)
                zero = c.centered_moments(self.w, self.base, x, np.zeros(2))
                self.assertAlmostEqual(zero["centered_ex_macro"], m["uncentered_ex_macro"])

    def test_document_streaming_statistics_are_additive(self):
        x = self.cal["ru"]
        b = c.fit_constant(self.w, self.base, self.cal)
        together = c.measure_one(self.w, self.base, x, b)
        separately = [c.measure_one(self.w, self.base, line[None], b) for line in x]
        self.assertEqual(together, c.centered_moments(self.w, self.base, self.cal, b)["by_lang"]["ru"])
        for field in ("energy", "uncentered_sse", "centered_sse", "bias_energy", "cross", "n_positions"):
            self.assertAlmostEqual(together[field], sum(r[field] for r in separately))

    def test_rejects_bad_inputs(self):
        for bad in ({}, {"ru": self.cal["ru"]}, dict(self.cal, en=np.zeros((1, 2))),
                    dict(self.cal, en=np.array([[float("inf"), 0.]])),
                    dict(self.cal, en=np.zeros((1, 3)))):
            with self.assertRaises(ValueError):
                c.fit_constant(self.w, self.base, bad)
        with self.assertRaises(ValueError):
            c.centered_moments(self.w, self.base, self.cal, np.ones((1, 2)))


class ArtifactTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        arr = (np.arange(1536**2, dtype="f4") % 11).reshape(c.SHAPE)
        cls.w = (arr - 5.) / 32.
        cls.base, cls.budget = c.fit_bias_scalar(cls.w)
        cls.reduced, _ = s28.fit_reduced(cls.w)
        cls.cal = {"ru": np.eye(1536, dtype="f4")[:3], "en": np.eye(1536, dtype="f4")[4:8]}
        cls.primary, cls.report = c.fit_bias(cls.w, cls.base, cls.cal)

    def test_full_wire_and_unchanged_decoded_base(self):
        self.assertEqual(len(self.base), 385120)
        self.assertEqual(self.budget["bytes"], 385120)
        self.assertEqual(len(self.budget["tiles"]), 36)
        self.assertEqual(len(self.primary), 388256)
        self.assertEqual(self.primary[:64],
                         struct.pack("<8sIIIIIQQ20s", b"V29BIAS1", 1, 1536, 1536, 1, 1536, 385120, 3072,
                                     bytes(20)))
        self.assertEqual(self.primary[64:385184], self.base)
        dec, b, mode = c.decode_bias(self.primary)
        self.assertEqual((dec.shape, dec.dtype, b.shape, b.dtype, mode),
                         (c.SHAPE, np.dtype("f4"), (1536,), np.dtype("f4"), c.BIAS_ONLY))
        np.testing.assert_array_equal(dec, c.decode_bias_scalar(self.base))
        self.assertEqual(c.pack_bias(self.base, b), self.primary)
        c2, b2, _ = c.decode_bias(self.primary)
        self.assertEqual(c2.tobytes(), dec.tobytes())
        self.assertEqual(b2.tobytes(), b.tobytes())
        direct = c.centered_moments(self.w, dec, self.cal, b)
        self.assertEqual(direct, self.report["calibration_packed"])
        self.assertTrue(self.report["equal_budget"])
        json.dumps(self.report, allow_nan=False)
        json.dumps(self.budget, allow_nan=False)
        delta = self.w.astype("f8") - dec
        self.assertAlmostEqual(self.budget["selected_sse"], np.square(delta).sum())
        a = self.budget["selected_accounting"]
        self.assertEqual(a["used_bytes"] + a["reserved_bytes"], len(self.base))

    def test_separate_same_base_mode_and_fp16_validation(self):
        blob, report = c.fit_bias(self.w, self.reduced, self.cal)
        self.assertEqual(len(blob), 366752)
        self.assertNotEqual(len(blob), len(self.primary))
        self.assertFalse(report["equal_budget"])
        w, b, mode = c.decode_bias(blob)
        self.assertEqual(mode, c.SMINUS_BIAS)
        np.testing.assert_array_equal(w, s28.decode_reduced(self.reduced))
        self.assertEqual(c.pack_bias(self.reduced, b), blob)
        for bad in (np.ones(1536)*1e10, np.ones(1536)*np.nan, np.empty(1535)):
            with self.assertRaises(ValueError):
                c.pack_bias(self.base, bad)
        with self.assertRaises(ValueError):
            c.decode_bias(mutate(blob, 20, b"\x01"))

    def test_rejects_noncanonical_header_body_or_eof(self):
        b = self.primary
        bads = (b"", b[:-1], b+b"\x00", bytearray(b), mutate(b, 0), mutate(b, 8), mutate(b, 12),
                mutate(b, 16), mutate(b, 20), mutate(b, 24), mutate(b, 28), mutate(b, 36), mutate(b, 44),
                mutate(b, 64), mutate(b, 64+15), mutate(b, 64+32+32*10697),
                mutate(b, len(b)-2, b"\x00\x7c"))
        for orig in bads:
            with self.assertRaises(ValueError):
                c.decode_bias(orig)


if __name__ == "__main__":
    unittest.main()
