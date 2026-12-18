"""V29 locked raw-record checks, paired statistics and decision; no model I/O."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
import math
import re

import numpy as np

LANGS = ("ru", "en")
METHODS = ("original", "s", "s_minus", "lr4_ew", "random_28118", "lr4_x", "bias_only")
BANDS = ("0", "1_15", "16_63", "64_plus")
DOCS_PER_LANGUAGE = 16
MIN_N_TARGETS, MAX_N_TARGETS = 384, 512
QWEN_VOCAB_SIZE = 151_936
SEED = 29029
RESAMPLES = 20_000
ALPHA = .05
FAMILY_SIZE = 9
TAILS_PCT = (100 * ALPHA / (2 * FAMILY_SIZE), 100 * (1 - ALPHA / (2 * FAMILY_SIZE)))
BPT_MARGIN = .010
REL_KL_MARGIN = .10
AGREEMENT_MARGIN = .005
TRUE_TOP1_FLOOR = Fraction(-1, 400)  # -0.25 percentage point, exact count ratio
KL_DENOM_MIN = 1e-8
FIELDS = ("n_targets", "sum_bits", "sum_kl_nats", "top1_correct", "top1_agreement", "kl_negative_rounded")
COUNTS = ("top1_correct", "top1_agreement", "kl_negative_rounded")
SUMS = ("sum_bits", "sum_kl_nats")
SHA256 = re.compile(r"[0-9a-f]{64}")
COMPARISONS = {
    "bpt_vs_s_macro": ("bpt", "s", "macro", "bits/target"),
    "bpt_vs_s_ru": ("bpt", "s", "ru", "bits/target"),
    "bpt_vs_s_en": ("bpt", "s", "en", "bits/target"),
    "rel_kl_vs_s_macro": ("kl", "s", "macro", "relative_fraction"),
    "agreement_vs_s_macro": ("agreement", "s", "macro", "fraction"),
    "bpt_vs_random_macro": ("bpt", "random_28118", "macro", "bits/target"),
    "kl_vs_random_macro": ("kl", "random_28118", "macro", "nat/target"),
    "bpt_vs_bias_macro": ("bpt", "bias_only", "macro", "bits/target"),
    "kl_vs_bias_macro": ("kl", "bias_only", "macro", "nat/target"),
}
MECHANISM = ("bpt_vs_random_macro", "kl_vs_random_macro", "bpt_vs_bias_macro", "kl_vs_bias_macro")


def _need(ok, reason):
    if not ok:
        raise ValueError(reason)


def _mapping(obj, title):
    _need(isinstance(obj, Mapping), f"{title}: mapping required")
    return obj


def _entry(raw, n, title, *, original):
    obj = _mapping(raw, title)
    _need(type(obj.get("n_targets")) is int and obj["n_targets"] == n, f"{title}: target count mismatch")
    for field in SUMS:
        v = obj.get(field)
        _need(type(v) in (float, int) and math.isfinite(v) and v >= 0.0, f"{title}: bad {field}")
    for field in COUNTS:
        v = obj.get(field)
        _need(type(v) is int and 0 <= v <= n, f"{title}: bad {field}")
    if original:
        _need(obj["top1_agreement"] == n and obj["sum_kl_nats"] <= n * 1e-12,
              f"{title}: Original self comparison corrupt")
    return {f: obj[f] for f in FIELDS}


def _verify(scores_by_doc, frozen_documents):
    raw = _mapping(scores_by_doc, "scores_by_doc")
    _need(isinstance(frozen_documents, Sequence) and not isinstance(frozen_documents, (str, bytes)),
          "frozen_documents: ordered document sequence required")
    _need(len(frozen_documents) == len(LANGS) * DOCS_PER_LANGUAGE, "bad frozen document count")
    ids, digests = {}, set()
    for entry in frozen_documents:
        fd = _mapping(entry, "frozen document")
        doc, lang, digest = fd.get("id"), fd.get("lang"), fd.get("ids_sha256")
        n, b = fd.get("n_targets"), fd.get("utf8_bytes")
        _need(isinstance(doc, str) and doc and doc not in ids, "invalid or repeated frozen ID")
        _need(lang in LANGS and isinstance(digest, str) and SHA256.fullmatch(digest) and digest not in digests,
              "bad language or repeated/invalid token digest")
        _need(type(n) is int and MIN_N_TARGETS <= n <= MAX_N_TARGETS, f"{doc}: frozen length outside 384–512")
        _need(type(b) is int and b > 0, f"{doc}: bad frozen byte count")
        ids[doc] = fd
        digests.add(digest)
    _need(set(raw) == set(ids), "scored document IDs differ from frozen manifest")
    truth = {}
    for doc, fd in ids.items():
        row = _mapping(raw[doc], doc)
        for k in ("lang", "ids_sha256", "n_targets", "utf8_bytes", "genre", "source_id", "text_sha256"):
            if k in fd:
                _need(type(row.get(k)) is type(fd[k]) and row[k] == fd[k], f"{doc}: {k} mismatch")
        if "id" in row:
            _need(row["id"] == doc, f"{doc}: repeated ID mismatch")
        if "vocab_size" in row:
            v = row["vocab_size"]
            _need(type(v) is int and v == QWEN_VOCAB_SIZE, f"{doc}: incomplete or unexpected vocabulary")
        arms = _mapping(row.get("candidates"), f"{doc}/candidates")
        _need(set(arms) == set(METHODS), f"{doc}: incomplete or unexpected candidate family")
        n = fd["n_targets"]
        expected = dict(zip(BANDS, (1, 15, 48, n - 64)))
        data = {}
        for name in METHODS:
            title = f"{doc}/{name}"
            a = _entry(arms[name], n, title, original=(name == "original"))
            bins = _mapping(arms[name].get("bands"), f"{title}/bands")
            _need(set(bins) == set(BANDS), f"{title}: position bands changed")
            a["bands"] = {bin_: _entry(bins[bin_], expected[bin_], f"{title}/{bin_}",
                                       original=(name == "original")) for bin_ in BANDS}
            for field in ("n_targets", *COUNTS):
                _need(sum(a["bands"][b][field] for b in BANDS) == a[field],
                      f"{title}: band sums disagree for {field}")
            for field in SUMS:
                subtotal = math.fsum(a["bands"][b][field] for b in BANDS)
                _need(math.isclose(subtotal, a[field], rel_tol=2e-12, abs_tol=1e-10),
                      f"{title}: band sums disagree for {field}")
            data[name] = a
        truth[doc] = data
    cohorts = {l: tuple(sorted(id_ for id_, row in ids.items() if row["lang"] == l)) for l in LANGS}
    _need(all(len(which) == DOCS_PER_LANGUAGE for which in cohorts.values()), "invalid RU/EN cohort counts")
    return ids, truth, cohorts


def _sum(vals):
    return math.fsum(vals)


def _summaries_and_vectors(ids, truth, cohorts):
    raw = {}
    descriptive = {}
    rng = np.random.Generator(np.random.PCG64(SEED))
    chosen = {l: rng.integers(0, len(cohorts[l]), size=(RESAMPLES, len(cohorts[l])), dtype=np.int64)
              for l in LANGS}
    metrics = {"bpt": "sum_bits", "kl": "sum_kl_nats", "agreement": "top1_agreement"}
    n = {l: np.asarray([ids[k]["n_targets"] for k in cohorts[l]], dtype=np.int64) for l in LANGS}
    den = {l: n[l][chosen[l]].sum(axis=1, dtype=np.int64) for l in LANGS}
    point, reps = {}, {}
    for meth in METHODS:
        by_lang = {}
        for lang in LANGS:
            documents = cohorts[lang]
            fields = {}
            n_total = int(n[lang].sum())
            utf8_total = sum(ids[k]["utf8_bytes"] for k in documents)
            rows = [truth[k][meth] for k in documents]
            totals = {f: _sum(a[f] for a in rows) for f in SUMS}
            totals.update({f: sum(a[f] for a in rows) for f in COUNTS})
            totals.update(n_targets=n_total, utf8_bytes=utf8_total, n_documents=len(documents))
            for metric, field in metrics.items():
                a = np.array([r[field] for r in rows], dtype=np.float64)
                raw[(meth, lang, metric)] = a
                reps[(meth, lang, metric)] = a[chosen[lang]].sum(axis=1, dtype=np.float64) / den[lang]
                point[(meth, lang, metric)] = totals[field] / n_total
            fields.update(
                bpt=totals["sum_bits"] / n_total, bpb=totals["sum_bits"] / utf8_total,
                kl=totals["sum_kl_nats"] / n_total, top1_accuracy=totals["top1_correct"] / n_total,
                top1_agreement=totals["top1_agreement"] / n_total)
            by_lang[lang] = {**totals, **fields}
        for metric in metrics:
            point[(meth, "macro", metric)] = _sum(point[(meth, l, metric)] for l in LANGS) / 2
            reps[(meth, "macro", metric)] = sum(reps[(meth, l, metric)] for l in LANGS) / 2
        descriptive[meth] = {
            "by_lang": by_lang, "macro_equal_language": {
                f: _sum(by_lang[l][f] for l in LANGS) / 2
                for f in ("bpt", "bpb", "kl", "top1_accuracy", "top1_agreement")
            },
        }
    # Agreement is a difference of exact integer counts. Form the macro
    # rational once, so an exactly -0.005 CI endpoint does not pass strict NI
    # because two independently rounded accuracies were subtracted.
    diffs = {
        l: np.asarray([truth[k]["lr4_x"]["top1_agreement"] - truth[k]["s"]["top1_agreement"]
                       for k in cohorts[l]], dtype=np.int64)
        for l in LANGS
    }
    ru_n, en_n = (int(n[l].sum()) for l in LANGS)
    ru_d, en_d = (int(diffs[l].sum()) for l in LANGS)
    agreement_point = (ru_d * en_n + en_d * ru_n) / (2 * ru_n * en_n)
    ru_b, en_b = (diffs[l][chosen[l]].sum(axis=1, dtype=np.int64) for l in LANGS)
    agreement_samples = (ru_b * den["en"] + en_b * den["ru"]) / (2 * den["ru"] * den["en"])
    return raw, n, point, reps, descriptive, (agreement_point, agreement_samples)


def _contrast_values(point, reps, exact_agreement):
    pkl = point[("s", "macro", "kl")]
    rkl = reps[("s", "macro", "kl")]
    min_boot = float(rkl.min())
    stable = pkl > KL_DENOM_MIN and min_boot > KL_DENOM_MIN
    stability = {
        "stable": bool(stable), "min_exclusive": KL_DENOM_MIN,
        "scalar_kl_at_point": pkl, "scalar_kl_min_bootstrap": min_boot,
        "bootstrap_at_or_below_min": int((rkl <= KL_DENOM_MIN).sum()),
    }
    out = {}
    for name, (metric, other, l, unit) in COMPARISONS.items():
        source, comp = ("lr4_x", l, metric), (other, l, metric)
        if name == "rel_kl_vs_s_macro":
            if not stable:
                out[name] = {"point": None, "ci": None, "unit": unit}
                continue
            delta = point[source] / point[comp] - 1
            sampled = reps[source] / reps[comp] - 1
        elif name == "agreement_vs_s_macro":
            delta, sampled = exact_agreement
        else:
            delta = point[source] - point[comp]
            sampled = reps[source] - reps[comp]
        v = np.percentile(sampled, TAILS_PCT, method="linear")
        _need(math.isfinite(delta) and np.isfinite(v).all(), f"nonfinite contrast: {name}")
        out[name] = {"point": float(delta), "ci": [float(x) for x in v], "unit": unit}
    return out, stability


def _sensitivity(raw, n, cohorts):
    """Leave a document out by language; never part of a GO or NO_GO rule."""
    data = {}
    def metric_rate(meth, lang, metric, skip_lang, skip_idx):
        vec = raw[(meth, lang, metric)]
        nums = n[lang]
        if lang == skip_lang:
            indices = [j for j in range(len(vec)) if j != skip_idx]
            return _sum(vec[j] for j in indices) / sum(int(nums[j]) for j in indices)
        return _sum(vec) / int(nums.sum())
    for name, (metric, other, cohort, unit) in COMPARISONS.items():
        points = []
        unavailable = 0
        for sl in LANGS:
            for j in range(len(cohorts[sl])):
                lan = (cohort,) if cohort in LANGS else LANGS
                p = _sum(metric_rate("lr4_x", l, metric, sl, j) for l in lan) / len(lan)
                q = _sum(metric_rate(other, l, metric, sl, j) for l in lan) / len(lan)
                if name == "rel_kl_vs_s_macro":
                    if q <= KL_DENOM_MIN:
                        unavailable += 1
                        continue
                    points.append(p / q - 1)
                else:
                    points.append(p - q)
        data[name] = {"range": [min(points), max(points)] if points else None,
                      "n_valid": len(points), "n_undefined": unavailable, "unit": unit}
    return data


def _pass_fail(c, description):
    b = c["bpt_vs_s_macro"]
    k = c["rel_kl_vs_s_macro"]
    ag = c["agreement_vs_s_macro"]
    strict = [c[f"bpt_vs_s_{l}"] for l in LANGS]
    # Check upper bound against zero, not the practical effect size, for GO.
    # A decisive confidence bound can *exclude* practical usefulness for NO_GO.
    inferential_pass = (
        b["point"] <= -BPT_MARGIN and b["ci"][1] < 0 and k["ci"] is not None
        and k["point"] <= -REL_KL_MARGIN and k["ci"][1] < 0
        and all(x["point"] < 0 and x["ci"][1] < 0 for x in strict)
        and ag["ci"][0] > -AGREEMENT_MARGIN
    )
    no_go = []
    if b["ci"][0] > -BPT_MARGIN:
        no_go.append("macro_bpt_ci_excludes_required_0.010_gain")
    if k["ci"] is not None and k["ci"][0] > -REL_KL_MARGIN:
        no_go.append("relative_macro_kl_ci_excludes_required_10pct_gain")
    for lang, x in zip(LANGS, strict):
        if x["ci"][0] >= 0:
            no_go.append(f"{lang}_bpt_ci_excludes_strict_gain")
    if ag["ci"][1] <= -AGREEMENT_MARGIN:
        no_go.append("teacher_agreement_ci_excludes_noninferiority")
    exact_top1_delta = sum(
        Fraction(description["lr4_x"]["by_lang"][l]["top1_correct"] - description["s"]["by_lang"][l]["top1_correct"],
                 description["s"]["by_lang"][l]["n_targets"]) for l in LANGS
    ) / len(LANGS)
    top1_pass = exact_top1_delta >= TRUE_TOP1_FLOOR
    if no_go:
        verdict = "NO_GO"
        reason = "decisive_preregistered_interval_exclusion"
    elif inferential_pass and top1_pass:
        verdict = "GO"
        reason = "all_primary_and_secondary_gates_pass"
    else:
        verdict = "INCONCLUSIVE"
        if not k["ci"]:
            reason = "relative_kl_denominator_undefined_or_unstable"
        elif not top1_pass and inferential_pass:
            reason = "true_top1_secondary_point_guard_failed"
        else:
            reason = "one_or_more_required_criteria_not_yet_established"
    checks = {name: c[name]["ci"][1] < 0 for name in MECHANISM}
    mechanism = "SUPPORTED" if verdict == "GO" and all(checks.values()) else "NOT_ESTABLISHED"
    return verdict, mechanism, {
        "reason": reason, "interval_criteria_pass": bool(inferential_pass),
        "decisive_exclusions": no_go, "mechanism_ci_upper_negative": checks,
        "true_top1_point_guard": {
            "delta_vs_s_macro": float(exact_top1_delta), "floor_inclusive": float(TRUE_TOP1_FLOOR),
            "passes": bool(top1_pass), "unit": "fraction", "in_confidence_family": False,
        }
    }


def _stop(reason):
    return {"decision": "STOP", "mechanism": "NOT_ESTABLISHED", "stop_reason": reason, "contrasts": {}}


def evaluate_decision(scores_by_doc, *, frozen_documents, identity_verified, complete):
    """Reject missing identity/complete coverage before any statistical inference.

    scores_by_doc: ID -> {lang, ids_sha256, utf8_bytes, n_targets, candidates};
    candidates is score_hidden(...)[ 'candidates' ], with all seven fixed arms.
    Independent frozen_documents: sequence of {id, lang, ids_sha256,
    utf8_bytes, n_targets}, with optional frozen genre/source_id/text_sha256
    fields that then also have to match. Pass identity_verified only after
    the exact model and V28 replay proof, bias wire lock and preflight; pass
    complete only after both restoration and final smoke pass.
    """
    if identity_verified is not True:
        return _stop("STOP_IDENTITY: required exact run identity not verified")
    if complete is not True:
        return _stop("STOP_INCOMPLETE: complete paired evaluation not verified")
    try:
        ids, truth, cohorts = _verify(scores_by_doc, frozen_documents)
        raw, n, point, reps, descriptive, exact_agreement = _summaries_and_vectors(ids, truth, cohorts)
        contrasts, klcheck = _contrast_values(point, reps, exact_agreement)
        verdict, mechanism, gates = _pass_fail(contrasts, descriptive)
        return {
            "decision": verdict, "mechanism": mechanism, "stop_reason": None,
            "contrasts": contrasts, "gates": gates, "kl_scalar_denominator": klcheck,
            "descriptive": descriptive, "leave_one_document_out": _sensitivity(raw, n, cohorts),
            "bootstrap": {"paired": True, "unit": "document", "family_size": FAMILY_SIZE,
                          "n_resamples": RESAMPLES, "seed": SEED, "rng": "PCG64",
                          "language_draw_order": list(LANGS),
                          "document_order": {l: list(cohorts[l]) for l in LANGS},
                          "percentiles": list(TAILS_PCT), "quantile_method": "linear"},
        }
    except (ValueError, KeyError, TypeError, ArithmeticError) as err:
        return _stop(f"STOP_METRICS: {err}")

