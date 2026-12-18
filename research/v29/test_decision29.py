"""CPU synthetic tests only, no corpus, model, GPU, or network."""
from copy import deepcopy
import hashlib
import unittest

import numpy as np

from v29 import decision29 as d


def _metrics(n, bits, kl, correct, agreement):
    bins = {}
    done = 0
    for name, count in zip(("0", "1_15", "16_63", "64_plus"), (1, 15, 48, n - 64)):
        # Round by cumulative boundary so integer quantities add up exactly.
        def pack(total):
            return total * (done + count) // n - total * done // n
        bins[name] = {
            "n_targets": count, "sum_bits": count * bits, "sum_kl_nats": count * kl,
            "top1_correct": pack(correct), "top1_agreement": pack(agreement), "kl_negative_rounded": 0,
        }
        done += count
    return {"n_targets": n, "sum_bits": n * bits, "sum_kl_nats": n * kl,
            "top1_correct": correct, "top1_agreement": agreement, "kl_negative_rounded": 0, "bands": bins}


def _fixture(*, true_diff=0, bpt=lambda lang, i: 1.94, s_kl=lambda lang, i: .30,
             bias=2.0, s_agreement=.80, lr_agreement=.82, variable_sizes=False):
    docs = []
    raw = {}
    defaults = (
        ("original", 1.90, 0.0, .34, 1.00),
        ("s", 2.00, .30, .30, s_agreement),
        ("s_minus", 2.08, .35, .29, .72),
        ("lr4_ew", 2.05, .34, .29, .72),
        ("random_28118", 1.98, .24, .30, .75),
        ("lr4_x", 1.94, .20, .30, lr_agreement),
        ("bias_only", bias, .27, .30, .75),
    )
    for lang in ("ru", "en"):
        for i in range(16):
            doc = f"{lang}-{i + 1:02}"
            n = 400 if not variable_sizes else 384 + 8 * i + (4 if lang == "en" else 0)
            meta = {
                "id": doc, "lang": lang, "n_targets": n, "utf8_bytes": n * (8 if lang == "ru" else 4) + i,
                "ids_sha256": hashlib.sha256(doc.encode()).hexdigest(),
                "genre": "synthetic",
            }
            docs.append(meta)
            row = {}
            for name, brate, klrate, acc, agree in defaults:
                if name == "lr4_x":
                    brate = bpt(lang, i)
                if name == "s":
                    klrate = s_kl(lang, i)
                correct = round(acc * n) + (true_diff if name == "lr4_x" else 0)
                row[name] = _metrics(n, brate, klrate, correct, round(agree * n))
            raw[doc] = {**meta, "candidates": row}
    return raw, docs


def _call(pair, *, identity=True, complete=True):
    return d.evaluate_decision(pair[0], frozen_documents=pair[1], identity_verified=identity, complete=complete)


class DecisionTests(unittest.TestCase):
    def test_primary_go_and_mechanism_on_exact_rates(self):
        ret = _call(_fixture())
        self.assertEqual((ret["decision"], ret["mechanism"]), ("GO", "SUPPORTED"))
        self.assertEqual(set(ret["contrasts"]), set(d.COMPARISONS))
        self.assertEqual(ret["bootstrap"]["language_draw_order"], ["ru", "en"])
        self.assertEqual(ret["bootstrap"]["n_resamples"], 20_000)
        self.assertEqual(ret["bootstrap"]["family_size"], 9)
        self.assertAlmostEqual(ret["contrasts"]["bpt_vs_s_macro"]["point"], -.06)
        self.assertAlmostEqual(ret["contrasts"]["rel_kl_vs_s_macro"]["point"], -1 / 3)
        self.assertAlmostEqual(ret["contrasts"]["kl_vs_random_macro"]["point"], -.04)
        self.assertTrue(ret["gates"]["true_top1_point_guard"]["passes"])
        self.assertFalse(ret["gates"]["true_top1_point_guard"]["in_confidence_family"])
        self.assertEqual(ret["leave_one_document_out"]["agreement_vs_s_macro"]["n_valid"], 32)

    def test_mechanism_does_not_override_primary_go_or_no_go(self):
        ret = _call(_fixture(bias=1.92))
        self.assertEqual((ret["decision"], ret["mechanism"]), ("GO", "NOT_ESTABLISHED"))
        self.assertGreater(ret["contrasts"]["bpt_vs_bias_macro"]["point"], 0)
        ret = _call(_fixture(bpt=lambda _l, _i: 1.997))
        self.assertEqual((ret["decision"], ret["mechanism"]), ("NO_GO", "NOT_ESTABLISHED"))
        self.assertIn("macro_bpt_ci_excludes_required_0.010_gain", ret["gates"]["decisive_exclusions"])

    def test_teacher_agreement_primary_vs_true_top1_secondary(self):
        ret = _call(_fixture(true_diff=-1))
        self.assertEqual(ret["decision"], "GO")
        self.assertEqual(ret["gates"]["true_top1_point_guard"]["delta_vs_s_macro"], -.0025)
        ret = _call(_fixture(true_diff=-2))
        self.assertEqual(ret["decision"], "INCONCLUSIVE")
        self.assertEqual(ret["gates"]["reason"], "true_top1_secondary_point_guard_failed")
        self.assertTrue(ret["gates"]["interval_criteria_pass"])
        strict = _call(_fixture(lr_agreement=.795))
        # Rounding to 400 targets is exact; unambiguous -0.5 p.p. boundary excludes strict NI.
        self.assertEqual(strict["decision"], "NO_GO")
        self.assertIn("teacher_agreement_ci_excludes_noninferiority", strict["gates"]["decisive_exclusions"])
        strict = _call(_fixture(s_agreement=.015, lr_agreement=.01))
        self.assertEqual(strict["contrasts"]["agreement_vs_s_macro"]["ci"], [-.005, -.005])
        self.assertEqual(strict["decision"], "NO_GO")

    def test_undefined_kl_reference_or_replica_is_not_scored(self):
        ret = _call(_fixture(s_kl=lambda _l, _i: 0.0))
        self.assertEqual(ret["decision"], "INCONCLUSIVE")
        self.assertIsNone(ret["contrasts"]["rel_kl_vs_s_macro"]["point"])
        self.assertIsNone(ret["contrasts"]["rel_kl_vs_s_macro"]["ci"])
        self.assertEqual(ret["kl_scalar_denominator"]["bootstrap_at_or_below_min"], 20_000)
        ret = _call(_fixture(s_kl=lambda _l, i: 1.0 if i == 0 else 0.0))
        self.assertGreater(ret["kl_scalar_denominator"]["scalar_kl_at_point"], 1e-8)
        self.assertGreater(ret["kl_scalar_denominator"]["bootstrap_at_or_below_min"], 0)
        self.assertEqual(ret["decision"], "INCONCLUSIVE")
        ret = _call(_fixture(s_kl=lambda _l, _i: 0.0, bpt=lambda _l, _i: 2.01))
        self.assertEqual(ret["decision"], "NO_GO")

    def test_no_gain_in_one_language_and_uncertain_magnitude(self):
        ret = _call(_fixture(bpt=lambda l, _i: 2.01 if l == "en" else 1.90))
        self.assertEqual(ret["decision"], "NO_GO")
        self.assertIn("en_bpt_ci_excludes_strict_gain", ret["gates"]["decisive_exclusions"])
        ret = _call(_fixture(bpt=lambda _l, i: 1.93 if i < 8 else 2.05))
        self.assertEqual(ret["decision"], "INCONCLUSIVE")
        self.assertLess(ret["contrasts"]["bpt_vs_s_macro"]["ci"][0], -.010)

    def test_ratios_of_sums_and_independent_percentile_recompute(self):
        pair = _fixture(variable_sizes=True, bpt=lambda l, i: (1.80 + i * .016 + (l == "en") * .015))
        ret = _call(pair)
        raw, docs = pair
        rng = np.random.default_rng(29029)
        rates, points = [], []
        for l in ("ru", "en"):
            rows = [raw[k] for k in sorted(raw) if raw[k]["lang"] == l]
            counts = np.asarray([a["n_targets"] for a in rows])
            diff = np.asarray([a["candidates"]["lr4_x"]["sum_bits"] - a["candidates"]["s"]["sum_bits"] for a in rows])
            choices = rng.integers(16, size=(20_000, 16))
            rates.append(diff[choices].sum(axis=1) / counts[choices].sum(axis=1))
            points.append(diff.sum() / counts.sum())
        sample = np.sort((rates[0] + rates[1]) / 2)
        def interp(prob):
            idx = (len(sample) - 1) * prob
            a = int(idx)
            return sample[a] + (idx - a) * (sample[a + 1] - sample[a])
        got = ret["contrasts"]["bpt_vs_s_macro"]
        self.assertAlmostEqual(got["point"], sum(points) / 2, places=14)
        expected = [interp(.05 / 18), interp(1 - .05 / 18)]
        for actual, ref in zip(got["ci"], expected):
            self.assertAlmostEqual(actual, ref, places=14)
        self.assertEqual(ret, _call((dict(reversed(list(raw.items()))), list(reversed(docs)))))

    def test_identity_completion_schema_and_band_integrity_stop(self):
        pair = _fixture()
        self.assertTrue(_call(pair, identity=1)["stop_reason"].startswith("STOP_IDENTITY"))
        self.assertTrue(_call(pair, complete=False)["stop_reason"].startswith("STOP_INCOMPLETE"))
        for case in range(9):
            raw, docs = deepcopy(pair)
            row = raw[docs[0]["id"]]
            arm = row["candidates"]["s"]
            if case == 0:
                del raw[docs[0]["id"]]
            if case == 1:
                del row["candidates"]["bias_only"]
            if case == 2:
                row["ids_sha256"] = "0" * 64
            if case == 3:
                arm["bands"]["0"]["n_targets"] = 2
            if case == 4:
                arm["bands"]["1_15"]["sum_bits"] += .001
            if case == 5:
                arm["sum_kl_nats"] = float("nan")
            if case == 6:
                row["candidates"]["original"]["top1_agreement"] -= 1
            if case == 7:
                row["n_targets"] -= 1
            if case == 8:
                row["vocab_size"] = 8192
            result = _call((raw, docs))
            self.assertEqual(result["decision"], "STOP", case)
            self.assertEqual(result["contrasts"], {}, case)


if __name__ == "__main__":
    unittest.main()

