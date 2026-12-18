import hashlib
import json
import struct
import unittest

import numpy as np

from v27 import codecs as v27
from v28 import scalar28 as s


def changed(blob, offset, repl=b"\xff"):
    return blob[:offset] + repl + blob[offset + len(repl):]


class TileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        x = np.random.default_rng(42).standard_normal(s.TILE_SHAPE)
        cls.x = x
        cls.by_cap = {cap: dict((spec.name, (spec, b)) for spec, b in s._tile_candidates(x, cap))
                      for cap in (10100, 10099)}

    def test_wire_accounting_and_determinism(self):
        # Hardcoded arithmetic independent of the production field calculator.
        expected = {
            10100: ((469, 10100), (384, 9760), (938, 10100), (768, 9760), (23, 10099), (20, 9988)),
            10099: ((468, 10096), (384, 9760), (937, 10098), (768, 9760), (23, 10099), (20, 9988)),
        }
        names = ("affine_max", "affine_grid", "symmetric_max", "symmetric_grid", "mixed_max", "mixed_grid")
        for cap in expected:
            got = self.by_cap[cap]
            self.assertEqual(tuple(got), names)
            self.assertEqual(got, {sp.name: (sp, b) for sp, b in s._tile_candidates(self.x, cap)})
            for name, (count, used) in zip(names, expected[cap], strict=True):
                with self.subTest(cap=cap, candidate=name):
                    spec, b = got[name]
                    self.assertEqual((len(b), spec.count), (cap, count))
                    self.assertEqual((spec.accounting(cap)["used_bytes"], b[used:]), (used, bytes(cap - used)))
                    self.assertEqual(b[:32], struct.pack("<4sBBH24x", b"GQ28", spec.mode, spec.variant, count))
                    parsed, w = s._read_tile(b, cap)
                    self.assertEqual(parsed, spec)
                    self.assertEqual(w.shape, s.TILE_SHAPE)
                    self.assertTrue(np.isfinite(w).all())

    def test_independent_decode_mixed_high_plane(self):
        n = 23
        sp, b = self.by_cap[10100]["mixed_max"]
        self.assertEqual(sp.count, n)
        first_group = b[9248]
        self.assertEqual(len(set(b[9248:9248+n])), n)
        hi_start = 9248 + 5 * n
        b2 = changed(b, hi_start, bytes((b[hi_start] ^ 1,)))
        _, u = s._read_tile(b, 10100)
        _, v = s._read_tile(b2, 10100)
        pos = 256 * first_group
        ids = np.flatnonzero(u.reshape(-1) != v.reshape(-1))
        np.testing.assert_array_equal(ids, [pos])
        lo = b[1056 + pos//8] & 1
        hi = b[hi_start] & 1
        tab = (*struct.unpack_from("<2e", b, 32 + 4*first_group),
               *struct.unpack_from("<2e", b, 9248+n))
        self.assertEqual(u.flat[pos], tab[lo + 2*hi])
        self.assertEqual(v.flat[pos], tab[lo + 2*(1-hi)])

    def test_independent_scalar_group_boundary(self):
        for name, levels_per_group in (("affine_max", 2), ("symmetric_grid", 1)):
            sp, b = self.by_cap[10100][name]
            q, rem = divmod(65536, sp.count)
            _, w = s._read_tile(b, 10100)
            for group in (0, rem-1, rem, sp.count-1):
                start = group*q + min(rem, group)
                k = start + q - 1
                lo_at = 32 + 2*sp.count*levels_per_group
                code = (b[lo_at + k//8] >> (k%8)) & 1
                levels = struct.unpack_from(f"<{levels_per_group}e", b, 32 + 2*group*levels_per_group)
                self.assertEqual(w.flat[k], levels[code] if levels_per_group == 2 else (-1+2*code)*levels[0])

    def test_wire_rejects_malformed_records(self):
        _, a = self.by_cap[10100]["affine_grid"]
        _, y = self.by_cap[10100]["symmetric_max"]
        _, m = self.by_cap[10100]["mixed_max"]
        nan16 = b"\x00\x7e"
        for bad in (a[:-1], a+b"\x00", bytearray(a), changed(a, 0), changed(a, 4), changed(a, 5),
                    changed(a, 6), changed(a, 8), changed(a, 10099), changed(a, 32, nan16),
                    changed(a, 32, struct.pack("<2e", 4., -1.)),
                    changed(y, 32, struct.pack("<e", -1.)),
                    changed(m, 9249, m[9248:9249]), changed(m, 9271, nan16),
                    changed(m, 9271, struct.pack("<e", -65504.))):
            with self.assertRaises(ValueError):
                s._read_tile(bad, 10100)
        _, off_by_one = self.by_cap[10099]["affine_max"]
        with self.assertRaises(ValueError):
            s._read_tile(off_by_one + b"\x00", 10100)  # same length, but wrong group count for cap

    def test_grid_can_win_and_zero_ties_choose_original_family(self):
        q, rem = divmod(65536, 384)
        vals = [3.+(g%13)*.75 + 1.5*(np.arange(q + int(g<rem)) % 2) for g in range(384)]
        x = np.concatenate(vals).reshape(s.TILE_SHAPE)
        for cap in (10100, 10099):
            (sse, who, b), energy, rr = s._select_tile(x, cap)
            self.assertGreater(energy, 0)
            self.assertEqual((sse, who), (0., "affine_grid"))
            self.assertGreater(next(r["sse"] for r in rr if r["name"] == "affine_max"), 0.)
            np.testing.assert_array_equal(x, s._read_tile(b, cap)[1])
            (sse, who, _), energy, rr = s._select_tile(np.zeros(s.TILE_SHAPE), cap)
            self.assertEqual((sse, who, energy), (0., "affine_max", 0.))
            self.assertTrue(all(r["ew"] is None for r in rr))


class MatrixTests(unittest.TestCase):
    def test_full_legacy_serialization_and_receipt(self):
        zero = np.zeros(s.TILE_SHAPE)
        # Plain synthetic matrix, old implementation and header assembled
        # independently from the new public API. Not the historical l27 receipt.
        expected = struct.pack("<4sBIIB18x", b"V27C", 1, 1536, 1536, 1) + v27._scalar_fit(zero)*36
        sha = hashlib.sha256(expected).hexdigest()
        w = np.broadcast_to(np.float32(0.), s.SHAPE)
        got = s.fit_full(w, expected_sha256=sha)
        self.assertEqual(got, expected)
        self.assertEqual(len(got), 388256)
        self.assertEqual(s.decode_full(got).dtype, np.dtype("float32"))
        np.testing.assert_array_equal(s.decode_full(got), w)
        for bad in (got + b"\x00", got[:-1], changed(got, 15), changed(got, 32, b"SGN1")):
            with self.assertRaises(ValueError):
                s.decode_full(bad)
        with self.assertRaisesRegex(ValueError, "SHA mismatch"):
            s.fit_full(w, expected_sha256="0"*64)
        with self.assertRaisesRegex(ValueError, "lowercase SHA"):
            s.fit_full(w, expected_sha256="fake")

    def test_reduced_layout_roundtrip_eof_and_ew_accounting(self):
        # Exactly representable, distinct stripes exercise tile 1's discontinuity
        # at rows 1535 -> 0 of the next native column slab and the 20 -> 21 cap.
        pattern = (np.arange(1536, dtype=np.float32) % 13) / 16
        w = (pattern[:, None] + pattern[None, :] / 8).T
        blob, report = s.fit_reduced(w)
        self.assertEqual(len(blob), 363616)
        self.assertEqual(blob[:32], struct.pack("<4sBIIB18x", b"V28S", 1, 1536, 1536, 1))
        recon = s.decode_reduced(blob)
        self.assertEqual((recon.shape, recon.dtype), (s.SHAPE, np.dtype("float32")))
        direct_energy = np.square(w, dtype="f8").sum()
        direct_sse = np.square(w.astype("f8") - recon, dtype="f8").sum()
        self.assertAlmostEqual(report["weight_energy"], direct_energy)
        self.assertAlmostEqual(report["selected_sse"], direct_sse)
        self.assertAlmostEqual(report["selected_ew"], direct_sse / direct_energy)
        self.assertTrue(json.dumps(report, allow_nan=False))
        self.assertEqual([r["bytes"] for r in report["tiles"]], [10100]*20+[10099]*16)
        for r in (report["selected_accounting"], *report["candidates"].values(), *report["families"].values()):
            self.assertEqual(r["used_bytes"] + r["reserved_bytes"], 363616)
            self.assertEqual(sum(r[key] for key in ("header_bytes", "base_levels_bytes", "low_bits_bytes",
                                                   "upgrade_map_bytes", "extra_levels_bytes", "high_bits_bytes")),
                             r["used_bytes"])
            self.assertGreaterEqual(r["sse"], report["selected_sse"])
        for point in (0, 4, 5, 9, 13, 14, 32, 32+10100, 32+20*10100, 32+20*10100+10099):
            with self.assertRaises(ValueError):
                s.decode_reduced(changed(blob, point))
        with self.assertRaises(ValueError):
            s.decode_reduced(blob + b"\x00")
        with self.assertRaises(ValueError):
            s.decode_reduced(blob[:-1])
        with self.assertRaises(ValueError):
            s.fit_reduced(np.zeros((1, 1)))


if __name__ == "__main__":
    unittest.main()
