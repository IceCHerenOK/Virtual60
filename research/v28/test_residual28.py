"""CPU and synthetic only; no model, HF, Kaggle or GPU imports."""
import copy
import json
import struct
import unittest

import numpy as np

if __package__:
    from . import residual28 as r
else:
    import residual28 as r


class ResidualTests(unittest.TestCase):
    def test_fullwidth_and_macro_ratios(self):
        w = np.eye(2)
        docs = [r.ProjectionDoc("a", "ru", np.array([[1.0, 1.0], [2.0, 0.0]])),
                r.ProjectionDoc("b", "en", np.array([[0.0, 2.0]]))]
        s = r.score_projection(w, np.diag([0.0, 1.0]), docs)
        self.assertEqual((s["by_doc"]["a"]["sse"], s["by_doc"]["a"]["energy"]), (5.0, 6.0))
        self.assertEqual(s["by_lang"]["en"]["ex"], 0.0)
        self.assertEqual((s["ex_macro"], s["ew"]), (5 / 12, 0.5))
        s = r.score_projection(w, np.array([[0.0, 1.0], [0.0, 1.0]]), docs)
        self.assertEqual(s["by_doc"]["a"]["sse"], 4.0)  # cancellation before squaring
        self.assertEqual(r.score_projection(w, w, docs)["ex_macro"], 0.0)

    def test_weighted_oracle_vs_independent_dense_spectrum_and_random_order(self):
        g = np.random.default_rng(42)
        w = np.eye(7)
        minus = w - g.normal(size=w.shape)
        doc_x = g.normal(size=(15, 7))
        doc_x[:, -2] *= 1e-8
        doc_x[:, -1] *= 1e-10
        docs = [r.ProjectionDoc("ru", "ru", doc_x[:7]), r.ProjectionDoc("en", "en", doc_x[7:])]
        fit = r.fit_corrections(w, minus, docs)
        self.assertFalse(fit["failures"])
        self.assertEqual(fit["oracle"]["kept"], 5)
        f = fit["oracle"]
        z_independent = np.concatenate([d.positions / np.sqrt(2 * np.sum((d.positions @ w.T) ** 2))
                                        for d in docs], axis=0)
        dsv = np.linalg.svd(z_independent @ (w - minus).T, compute_uv=False)
        full = float(np.sum(dsv[4:] ** 2))
        self.assertGreaterEqual(f["discarded_energy"], 0.0)
        self.assertLessEqual(f["macro_lower"] - 1e-14, full)
        self.assertGreaterEqual(f["macro_upper"] + 1e-14, full)
        self.assertAlmostEqual(f["macro_upper"], f["realized_macro"], places=12)
        self.assertEqual(fit["selected_random"], min(r.RANDOM_KEYS,
                         key=lambda k: fit["calibration_quantized"][k]["ex_macro"]))
        again = r.fit_corrections(w, minus, docs)
        for key in r.RANDOM_KEYS:
            np.testing.assert_array_equal(fit["factors"][key].left, again["factors"][key].left)
            lp = fit["factors"][key].left.astype("<f2").astype(np.float64)
            rp = fit["factors"][key].right.astype("<f2").astype(np.float64)
            measured = r.score_projection(w, minus + lp @ rp, docs)
            self.assertEqual(fit["calibration_quantized"][key]["ex_macro"], measured["ex_macro"])

    def test_unstable_rank_is_not_replaced(self):
        w = np.eye(5)
        x = w[:2]
        docs = [r.ProjectionDoc("r", "ru", x), r.ProjectionDoc("e", "en", x)]
        fit = r.fit_corrections(w, w * 0.5, docs)
        self.assertIsNone(fit["oracle"])
        self.assertIsNone(fit["selected_random"])
        self.assertEqual(set(fit["failures"]), {r.LR4_X, *r.RANDOM_KEYS})

    def test_wire_strictness_and_consumption(self):
        n = r.SHAPE[0]
        f = r.Factor(np.eye(n, 4), np.eye(4, n), r.RANDOM_KEYS[2], 28119)
        wire = r.encode_correction(f)
        self.assertEqual((r.HEADER.size, len(wire)), (64, 24640))
        decoded = r.decode_correction(wire)
        self.assertEqual((decoded.seed, decoded.mode), (28119, r.RANDOM_KEYS[2]))
        self.assertEqual(r.encode_correction(decoded), wire)
        sentinel = b"s" * r.REDUCED_BYTES
        hybrid = r.pack_hybrid(sentinel, f)
        self.assertEqual((len(hybrid), hybrid[64:64 + r.REDUCED_BYTES]), (388256, sentinel))

        def verify_inner(data):
            self.assertEqual(data, sentinel)
            return np.zeros((n, n), dtype=np.float32)

        arr, metadata = r.unpack_hybrid(hybrid, decode_reduced=verify_inner)
        self.assertEqual(arr[:6, :6].diagonal().tolist(), [1.0, 1.0, 1.0, 1.0, 0.0, 0.0])
        self.assertEqual(metadata["total_bytes"], len(hybrid))
        for bad in (wire[:-1], wire + b"\x00", hybrid):
            with self.assertRaises(ValueError):
                r.decode_correction(bad)
        for offset in (0, 8, 12, 16, 20, 24, 28, 36, 44, 52):
            changed = bytearray(wire)
            changed[offset] ^= 0x80
            with self.subTest(offset=offset), self.assertRaises(ValueError):
                r.decode_correction(bytes(changed))
        for half in (b"\x00\x7c", b"\x00\x7e"):
            with self.assertRaises(ValueError):
                r.decode_correction(wire[:64] + half + wire[66:])
        mutated = wire[:64] + bytes(r.FACTOR_BYTES)
        with self.assertRaises(ValueError):
            r.decode_correction(mutated)
        with self.assertRaises(ValueError):
            r.encode_correction(r.Factor(f.left * 10**6, f.right, f.mode, f.seed))

    def test_calibration_stop_uncertainty_and_random_gate(self):
        def scores(ru, en):
            return {"ex_macro": (ru + en) / 2.0, "by_lang": {"ru": {"ex": ru}, "en": {"ex": en}}}

        a = scores(0.10, 0.10)
        red = scores(0.12, 0.12)
        fit = {"oracle": {"macro_lower": 0.09, "macro_upper": 0.091, "realized_macro": 0.091,
                          "realized_by_lang": {"ru": 0.09, "en": 0.092}},
               "selected_random": r.RANDOM_KEYS[0], "calibration_quantized": {r.LR4_X: scores(0.091, 0.092)}}
        res = r.calibration_gate(fit, a, red)
        self.assertEqual(res["decision"], "CONTINUE")
        self.assertAlmostEqual(res["required_reduction_fraction"], 0.2083333333333)
        self.assertIsNone(r.calibration_gate(fit, a, scores(0, 0))["required_reduction_fraction"])
        self.assertEqual(r.calibration_gate(fit, scores(0.004, 0.004), red)["decision"], "CALIBRATION_STOP")
        fit["oracle"].update(macro_upper=0.098, realized_macro=0.098)
        self.assertEqual(r.calibration_gate(fit, a, red)["decision"], "INCONCLUSIVE")
        fit["oracle"].update(macro_lower=0.097)
        self.assertEqual(r.calibration_gate(fit, a, red)["decision"], "CALIBRATION_STOP")
        fit["oracle"].update(macro_lower=0.08, macro_upper=0.085, realized_macro=0.085,
                             realized_by_lang={"ru": 0.11, "en": 0.06})
        self.assertEqual(r.calibration_gate(fit, a, red)["decision"], "CALIBRATION_STOP")

    @staticmethod
    def _raw(ratios, energies=(1.0, 9.0)):
        # Reverse insertion order: physical bootstrap must canonicalize IDs.
        out = {}
        for lang in ("en", "ru"):
            for i in reversed(range(len(energies))):
                _id = f"{lang}{i}"
                e = energies[i]
                out[_id] = {"id": _id, "lang": lang, "n_positions": i + 1,
                            "energy": e, "sse": e * ratios[i]}
        return {"by_doc": out}

    def test_bootstrap_go_and_pair_mismatch(self):
        raw = {"s": self._raw([0.2, 0.4]), r.LR4_X: self._raw([0.1, 0.2]),
               r.RANDOM_KEYS[1]: self._raw([0.15, 0.25])}
        result = r.bootstrap_decision(raw, r.RANDOM_KEYS[1])
        self.assertEqual(result["decision"], "GO")
        self.assertAlmostEqual(result["delta_vs_s"]["point"], -0.19)
        self.assertAlmostEqual(result["delta_vs_random"]["point"], -0.05)
        self.assertEqual(result["document_order"]["ru"], ["ru0", "ru1"])
        self.assertEqual(result, r.bootstrap_decision(raw, r.RANDOM_KEYS[1]))
        json.dumps(result, allow_nan=False)
        bad = copy.deepcopy(raw)
        bad[r.LR4_X]["by_doc"]["ru1"]["n_positions"] += 1
        with self.assertRaises(ValueError):
            r.bootstrap_decision(bad, r.RANDOM_KEYS[1])

    def test_bootstrap_does_not_confuse_lack_of_evidence_with_loss(self):
        raw = {"s": self._raw([0.20, 0.20]), r.LR4_X: self._raw([0.00, 0.21]),
               r.RANDOM_KEYS[0]: self._raw([0.21, 0.22])}
        result = r.bootstrap_decision(raw, r.RANDOM_KEYS[0])
        self.assertAlmostEqual(result["delta_vs_s"]["point"], -0.011)
        self.assertGreater(result["delta_vs_s"]["ci95"][1], 0.0)
        self.assertEqual(result["decision"], "INCONCLUSIVE")
        raw[r.LR4_X] = self._raw([0.21, 0.22])
        self.assertEqual(r.bootstrap_decision(raw, r.RANDOM_KEYS[0])["decision"], "NO_GO")


if __name__ == "__main__":
    unittest.main()
