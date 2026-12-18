"""V28.0 rank-four correction and paired EX acceptance (CPU NumPy, no model I/O).

Every reported EX, EW, bound, and delta is a ratio, not a percent. 0.005 is
0.50 percentage points. Calibration and heldout must be provided separately;
nothing in fitting accepts a test set. See V280_BREAK_EVEN.md for precedence.
"""
from __future__ import annotations

import argparse
import math
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np


SHAPE = (1536, 1536)
RANK = 4
LANGS = ("ru", "en")
LR4_X = "lr4_x"
LR4_EW = "lr4_ew"
RANDOM_SEEDS = (28117, 28118, 28119, 28120)
RANDOM_KEYS = tuple(f"random_{seed}" for seed in RANDOM_SEEDS)
CUTOFF = 1e-6
MARGIN = 0.005
BOOTSTRAP_SEED = 28028
BOOTSTRAP_N = 10_000
FULL_BYTES = 388_256
REDUCED_BYTES = 363_616
FACTOR_BYTES = 2 * RANK * sum(SHAPE)
HEADER = struct.Struct("<8sIIIIIQQQ12s")
MAGIC = b"V28HYB14"
CORRECTION_BYTES = HEADER.size + FACTOR_BYTES
_MODE = {LR4_X: 1, LR4_EW: 2, **dict.fromkeys(RANDOM_KEYS, 3)}


@dataclass(frozen=True)
class ProjectionDoc:
    id: str
    lang: str
    positions: np.ndarray


@dataclass(frozen=True)
class Factor:
    left: np.ndarray  # [out, 4], on output channels
    right: np.ndarray  # [4, in], on input channels
    mode: str
    seed: int = 0


def _finite_matrix(name, data, shape=None):
    a = np.asarray(data)
    if a.ndim != 2 or not a.size or a.dtype.kind != "f" or (shape is not None and a.shape != shape):
        raise ValueError(f"{name} does not have the required floating matrix shape {shape}")
    if not np.isfinite(a).all():
        raise ValueError(f"{name} has NaN/Inf")
    return a.astype(np.float64, copy=False)


def _factor_pair(factor):
    if factor.mode not in _MODE:
        raise ValueError("unsupported factor mode")
    expected_seed = int(factor.mode.split("_")[1]) if factor.mode in RANDOM_KEYS else 0
    if isinstance(factor.seed, bool) or factor.seed != expected_seed:
        raise ValueError("factor mode/seed mismatch")
    left = _finite_matrix("left factor", factor.left)
    right = _finite_matrix("right factor", factor.right)
    if left.shape[1] != RANK or right.shape[0] != RANK:
        raise ValueError("expected exactly four stored factor directions")
    return left, right


def _half_roundtrip(left, right):
    with np.errstate(over="ignore", invalid="ignore"):
        lh = left.astype("<f2")
        rh = right.astype("<f2")
    if not (np.isfinite(lh).all() and np.isfinite(rh).all()):
        raise ValueError("factor values not representable as finite FP16")
    # Underflow is allowed and paid for in post-wire scores. Losing a complete
    # independent direction is instead an explicitly stopped candidate.
    for matrix in (lh, rh):
        if np.linalg.matrix_rank(matrix.astype(np.float64)) < RANK:
            raise ValueError("factor loses rank on FP16 serialization")
    return lh, rh


def encode_correction(factor):
    """Strict 24,640 B correction (64 B header + 24,576 B FP16 factors)."""
    left, right = _factor_pair(factor)
    if (left.shape[0], right.shape[1]) != SHAPE:
        raise ValueError("V28 wire format only permits 1536×1536")
    lh, rh = _half_roundtrip(left, right)
    head = HEADER.pack(MAGIC, 1, *SHAPE, RANK, _MODE[factor.mode], REDUCED_BYTES,
                       FACTOR_BYTES, int(factor.seed), bytes(12))
    return head + lh.tobytes(order="C") + rh.tobytes(order="C")


def _parse_header(data):
    head = HEADER.unpack_from(data)
    magic, version, rows, cols, rank, mode, scalar_len, factor_len, seed, reserve = head
    if (magic, version, (rows, cols), rank, scalar_len, factor_len, reserve) != (
            MAGIC, 1, SHAPE, RANK, REDUCED_BYTES, FACTOR_BYTES, bytes(12)):
        raise ValueError("noncanonical V28 correction header, length, shape or reserve")
    if mode == 1 and seed == 0:
        return LR4_X, seed
    if mode == 2 and seed == 0:
        return LR4_EW, seed
    if mode == 3 and seed in RANDOM_SEEDS:
        return f"random_{seed}", seed
    raise ValueError("noncanonical V28 correction mode or random seed")


def decode_correction(data):
    """Reject wrong length, shape, mode, seed, version, reserve, rank and NaN/Inf."""
    if not isinstance(data, bytes) or len(data) != CORRECTION_BYTES:
        raise ValueError("correction must be exactly 24,640 immutable bytes")
    mode, seed = _parse_header(data)
    values = np.frombuffer(data, dtype="<f2", offset=HEADER.size)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite V28 FP16 factor value")
    left = values[:SHAPE[0] * RANK].reshape(SHAPE[0], RANK)
    right = values[SHAPE[0] * RANK:].reshape(RANK, SHAPE[1])
    if any(np.linalg.matrix_rank(a.astype(np.float64)) < RANK for a in (left, right)):
        raise ValueError("rank-deficient V28 serialized factors")
    return Factor(left, right, mode, seed)


def pack_hybrid(reduced_wire, factor):
    """Physical layout is header, S− stream, then both FP16 factors.

    Call unpack_hybrid before accepting the result; it validates the nested
    scalar packer's full wire (we do not duplicate that decoder's parser).
    """
    if not isinstance(reduced_wire, bytes) or len(reduced_wire) != REDUCED_BYTES:
        raise ValueError("unexpected reduced stream length")
    correction = encode_correction(factor)
    blob = correction[:HEADER.size] + reduced_wire + correction[HEADER.size:]
    if len(blob) != FULL_BYTES:
        raise RuntimeError("hybrid physical budget mismatch")
    return blob


def unpack_hybrid(blob, *, decode_reduced=None):
    if not isinstance(blob, bytes) or len(blob) != FULL_BYTES:
        raise ValueError("unexpected hybrid physical length")
    end = HEADER.size + REDUCED_BYTES
    factor = decode_correction(blob[:HEADER.size] + blob[end:])
    if decode_reduced is None:
        from .scalar28 import decode_reduced
    reduced = _finite_matrix("decoded reduced stream", decode_reduced(blob[HEADER.size:end]), SHAPE)
    return apply_correction(reduced, factor), {
        "mode": factor.mode, "seed": factor.seed, "header_bytes": HEADER.size,
        "factor_bytes": FACTOR_BYTES, "reduced_bytes": REDUCED_BYTES, "total_bytes": len(blob),
    }


def apply_correction(Wminus, factor):
    left, right = _factor_pair(factor)
    r = _finite_matrix("reduced weight", Wminus, (left.shape[0], right.shape[1]))
    fixed = r + left @ right
    if not np.isfinite(fixed).all():
        raise ValueError("nonfinite reconstructed projection")
    return fixed


def _blocks(docs, width):
    ids = set()
    result = []
    for doc in docs:
        if not isinstance(doc.id, str) or not doc.id or doc.id in ids or doc.lang not in LANGS:
            raise ValueError("duplicate/invalid projection document id or language")
        x = _finite_matrix("document activations", doc.positions)
        if x.shape[1] != width:
            raise ValueError("activation shape does not match projection")
        ids.add(doc.id)
        result.append((doc.id, doc.lang, x))
    if {lang for _, lang, _ in result} != set(LANGS):
        raise ValueError("both RU and EN are required")
    return result


def _energy(a):
    v = float(np.sum(a * a, dtype=np.float64))
    if not math.isfinite(v):
        raise ValueError("nonfinite energy")
    return v


def _projection_prepared(W, docs):
    ref = _energy(W)
    if ref <= 0.0:
        raise ValueError("reference weight energy must be positive")
    return ref, [(_id, lang, x, _energy(x @ W.T)) for _id, lang, x in _blocks(docs, W.shape[1])]


def _score_prepared(W, W_tilde, reference):
    ref, rows = reference
    residual = W - W_tilde
    raw = {
        _id: {"id": _id, "lang": lang, "n_positions": int(x.shape[0]),
              "sse": _energy(x @ residual.T), "energy": energy}
        for _id, lang, x, energy in rows
    }
    summary = {}
    for lang in LANGS:
        curr = [d for d in raw.values() if d["lang"] == lang]
        sse = math.fsum(d["sse"] for d in curr)
        energy = math.fsum(d["energy"] for d in curr)
        if energy <= 0.0:
            raise ValueError(f"reference projection energy must be positive for {lang}")
        summary[lang] = {"sse": sse, "energy": energy, "ex": sse / energy, "documents": len(curr)}
    return {"by_doc": raw, "by_lang": summary,
            "ex_macro": math.fsum(v["ex"] for v in summary.values()) / len(LANGS),
            "ew": _energy(residual) / ref}


def score_projection(W, recon, docs):
    """FP64 GEMM over full input width before squaring; equal language weight."""
    W = _finite_matrix("source weight", W)
    recon = _finite_matrix("candidate weight", recon, W.shape)
    return _score_prepared(W, recon, _projection_prepared(W, docs))


def _canonicalize(left, right):
    signs = np.sign(left[np.argmax(np.abs(left), axis=0), np.arange(RANK)])
    signs[signs == 0] = 1.0
    return left * signs, right * signs[:, None]


def _factor_svd(u, sigma, vt, mode, *, right_transform=None):
    if len(sigma) < RANK or sigma[RANK - 1] <= CUTOFF * sigma[0]:
        raise ValueError(f"fewer than four stable {mode} directions")
    root = np.sqrt(sigma[:RANK])
    left = u[:, :RANK] * root
    right = vt[:RANK, :] * root[:, None]
    if right_transform is not None:
        left, right = right_transform(left, right)
    left, right = _canonicalize(left, right)
    return Factor(left, right, mode)


def _weighted_factor(Z, R):
    # Work in the nonzero right-singular subspace of Z. T = U^T @ Z @ R^T
    # has the same singular spectrum as the projected output, avoiding a
    # second SVD with all position rows or explicit ill-conditioned C^(-1).
    _, s, vh = np.linalg.svd(Z, full_matrices=False)
    keep = s > s[0] * CUTOFF
    if np.count_nonzero(keep) < RANK or s[0] <= 0.0:
        raise ValueError("fewer than four stable calibration input directions")
    T_all = (s[:, None] * vh) @ R.T
    T = T_all[keep]
    ut, sigma, vht = np.linalg.svd(T, full_matrices=False)
    factor = _factor_svd(vht.T, sigma, ut.T, LR4_X,
                         right_transform=lambda left, right: (left, (right / s[keep]) @ vh[keep]))
    lower = _energy(sigma[RANK:])
    discarded = _energy(T_all[~keep])
    # Full rank-k optimum is bounded below by the projected optimum, and
    # above by the feasible truncated-space lift, paying for the omitted
    # energy. Do not claim the lower bound is the attained full optimum.
    return factor, {"macro_lower": lower, "macro_upper": lower + discarded,
                    "discarded_energy": discarded, "cutoff": CUTOFF,
                    "kept": int(keep.sum()), "available_directions": int(len(s)),
                    "full_available": bool(discarded == 0.0),
                    "singular_energies": {str(k): _energy(sigma[:k]) for k in (1, 2, 4, 8, 16, 32)}}


def _random_factor(Z, targets, width, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    q, upper = np.linalg.qr(rng.standard_normal((width, RANK)), mode="reduced")
    diag = np.sign(np.diag(upper))
    if np.any(diag == 0):
        raise ValueError("nonindependent random QR basis")
    q = q * diag
    coef, _, rank, _ = np.linalg.lstsq(Z @ q, targets, rcond=CUTOFF)
    if rank != RANK:
        raise ValueError("fewer than four stable random LS directions")
    u, sigma, vh = np.linalg.svd(coef.T, full_matrices=False)
    factor = _factor_svd(u, sigma, vh @ q.T, f"random_{seed}")
    return Factor(factor.left, factor.right, factor.mode, seed)


def fit_corrections(W, Wminus, cal_docs):
    """Fit frozen rank-four candidate and controls, using only W and cal_docs.

    Small synthetic shapes can test fitting but cannot be packed to V28 wire.
    Production calibration ranking uses encode_correction/decode_correction,
    never a score on the pre-FP16 factors. A failed variant is recorded, not
    silently replaced with a different seed, precision, rank or objective.
    """
    W = _finite_matrix("source weight", W)
    Wminus = _finite_matrix("reduced weight", Wminus, W.shape)
    reference = _projection_prepared(W, cal_docs)
    _, rows = reference
    scales = {}
    for lang in LANGS:
        d = math.fsum(energy for _, l, _, energy in rows if l == lang)
        if d <= 0.0:
            raise ValueError(f"nonpositive calibration norm for {lang}")
        scales[lang] = 1.0 / math.sqrt(2.0 * d)
    Z = np.concatenate([x * scales[lang] for _, lang, x, _ in rows], axis=0)
    R = W - Wminus
    targets = Z @ R.T
    factors, ideal, quantized, failures = {}, {}, {}, {}
    oracle = None

    def finish_one(factor):
        recon = apply_correction(Wminus, factor)
        ideal[factor.mode] = _score_prepared(W, recon, reference)
        if W.shape == SHAPE:
            decoded = decode_correction(encode_correction(factor))
        else:
            lp, rp = _half_roundtrip(*_factor_pair(factor))
            decoded = Factor(lp, rp, factor.mode, factor.seed)
        quantized[factor.mode] = _score_prepared(W, apply_correction(Wminus, decoded), reference)
        factors[factor.mode] = factor

    try:
        factor, oracle = _weighted_factor(Z, R)
        finish_one(factor)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
        failures[LR4_X] = str(error)
    if oracle is not None and LR4_X in ideal:
        oracle["realized_macro"] = ideal[LR4_X]["ex_macro"]
        oracle["realized_by_lang"] = {lang: ideal[LR4_X]["by_lang"][lang]["ex"] for lang in LANGS}
    try:
        finish_one(_factor_svd(*np.linalg.svd(R, full_matrices=False), LR4_EW))
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
        failures[LR4_EW] = str(error)
    for key, seed in zip(RANDOM_KEYS, RANDOM_SEEDS):
        try:
            finish_one(_random_factor(Z, targets, W.shape[1], seed))
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
            failures[key] = str(error)

    frozen_best = None
    if all(key in quantized for key in RANDOM_KEYS):
        frozen_best = min(RANDOM_KEYS, key=lambda key: quantized[key]["ex_macro"])
    return {"factors": factors, "selected_random": frozen_best, "oracle": oracle,
            "failures": failures, "calibration_ideal": ideal, "calibration_quantized": quantized}


def calibration_gate(fit, scores_s, scores_sminus):
    """Do not open test if ideal paid-size LR4-X does not pass calibration."""
    full = scores_s["ex_macro"]
    reduced = scores_sminus["ex_macro"]
    target = full - MARGIN
    needed = 1.0 - target / reduced if reduced > 0 else None
    base = {"s_ex_macro": full, "s_minus_ex_macro": reduced,
            "macro_target": target, "required_reduction_fraction": needed,
            "s_minus_already_meets_margin": reduced <= target}
    oracle = fit.get("oracle")
    if target < 0.0:
        return {**base, "decision": "CALIBRATION_STOP", "reason": "even zero error cannot meet margin"}
    if oracle is None or "realized_macro" not in oracle:
        return {**base, "decision": "INCONCLUSIVE", "reason": "weighted fit has no stable ideal correction"}
    lower, upper = oracle["macro_lower"], oracle["macro_upper"]
    numerical = 1e-12 + 1e-10 * max(1.0, upper)
    unrealized = abs(oracle["realized_macro"] - upper) > numerical
    if unrealized:
        return {**base, "decision": "INCONCLUSIVE", "reason": "realized lift disagrees with certified range"}
    if lower > target + numerical:
        return {**base, "decision": "CALIBRATION_STOP", "reason": "weighted ideal lower bound misses macro margin"}
    if upper > target:
        return {**base, "decision": "INCONCLUSIVE", "reason": "cutoff/numerics leave macro margin unresolved"}
    by_lang = {lang: oracle["realized_by_lang"][lang] - scores_s["by_lang"][lang]["ex"] for lang in LANGS}
    base["ideal_delta_vs_s_by_lang"] = by_lang
    if any(v >= 0.0 for v in by_lang.values()):
        return {**base, "decision": "CALIBRATION_STOP",
                "reason": "fixed macro-optimal lift does not improve both languages"}
    if fit.get("failures") or fit.get("selected_random") not in RANDOM_KEYS:
        return {**base, "decision": "INCONCLUSIVE", "reason": "one or more frozen wire candidates unavailable"}
    q = fit["calibration_quantized"][LR4_X]["ex_macro"]
    base["serialized_delta_vs_s_minus"] = q - reduced
    base["serialized_reduction_fraction"] = (1.0 - q / reduced) if reduced > 0 else None
    return {**base, "decision": "CONTINUE", "reason": "weighted ideal clears the frozen calibration gate"}


def paired_bootstrap(scores_by_name, random_key):
    """Shared document resamples by language, sorted doc IDs, NumPy PCG64."""
    if random_key not in RANDOM_KEYS or not {"s", LR4_X, random_key} <= scores_by_name.keys():
        raise ValueError("missing frozen candidate or preselected Random4")
    docs = scores_by_name["s"]["by_doc"]
    names = tuple(scores_by_name)
    e_runs, e_points, ordered_ids = {}, {}, {}
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    for lang in LANGS:
        ids = sorted(_id for _id, doc in docs.items() if doc["lang"] == lang)
        if not ids:
            raise ValueError("missing document cohort")
        ordered_ids[lang] = ids
        energies = np.array([docs[_id]["energy"] for _id in ids], dtype=np.float64)
        if not np.all(np.isfinite(energies) & (energies > 0.0)):
            raise ValueError("bootstrap requires positive finite energy on each document")
        choose = rng.integers(0, len(ids), size=(BOOTSTRAP_N, len(ids)), dtype=np.int64, endpoint=False)
        den = np.sum(energies[choose], axis=1, dtype=np.float64)
        for key in names:
            m = scores_by_name[key]["by_doc"]
            if m.keys() != docs.keys():
                raise ValueError("unmatched document identities in paired comparison")
            for _id in ids:
                if any(m[_id][tag] != docs[_id][tag] for tag in ("id", "lang", "n_positions", "energy")):
                    raise ValueError("unmatched document metadata or energy in paired comparison")
            errors = np.array([m[_id]["sse"] for _id in ids], dtype=np.float64)
            if not np.all(np.isfinite(errors) & (errors >= 0.0)):
                raise ValueError("bootstrap requires finite nonnegative SSE")
            e_runs[key, lang] = np.sum(errors[choose], axis=1, dtype=np.float64) / den
            e_points[key, lang] = math.fsum(errors) / math.fsum(energies)
    if sum(map(len, ordered_ids.values())) != len(docs):
        raise ValueError("unrecognized bootstrap document language")

    def ci(a):
        return [float(v) for v in np.percentile(a, [2.5, 97.5], method="linear")]

    def delta(comp):
        by_lang = {lang: e_points[LR4_X, lang] - e_points[comp, lang] for lang in LANGS}
        per_lang = {lang: e_runs[LR4_X, lang] - e_runs[comp, lang] for lang in LANGS}
        return {"point": math.fsum(by_lang.values()) / 2.0, "by_lang": by_lang,
                "ci95": ci((per_lang[LANGS[0]] + per_lang[LANGS[1]]) / 2.0),
                "by_lang_ci95": {lang: ci(per_lang[lang]) for lang in LANGS}}

    return {"delta_vs_s": delta("s"), "delta_vs_random": delta(random_key),
            "selected_random": random_key, "document_order": ordered_ids,
            "seed": BOOTSTRAP_SEED, "n_resamples": BOOTSTRAP_N, "units": "fraction"}


def bootstrap_decision(scores_by_name, random_key):
    result = paired_bootstrap(scores_by_name, random_key)
    a, b = result["delta_vs_s"], result["delta_vs_random"]
    if (a["point"] <= -MARGIN and a["ci95"][1] < 0.0
            and all(a["by_lang"][lang] < 0.0 for lang in LANGS)
            and b["point"] < 0.0 and b["ci95"][1] < 0.0):
        state = "GO"
    elif (a["ci95"][0] > -MARGIN or b["ci95"][0] >= 0.0
          or any(a["by_lang_ci95"][lang][0] >= 0.0 for lang in LANGS)):
        state = "NO_GO"
    else:
        state = "INCONCLUSIVE"
    return {**result, "decision": state, "margin": MARGIN}


def main(argv: Sequence[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", required=True)
    parser.parse_args(argv)
    import unittest
    if __package__:
        from . import test_residual28 as test_module
    else:
        import test_residual28 as test_module
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(test_module))
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
