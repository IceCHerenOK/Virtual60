"""Exact all-vocabulary teacher-forced scoring of one matched V29 document.

Input: final pre-head states [T,H] of each candidate, common FP32 head,
matched int64 text target IDs [T] and optional common Boolean mask [T].
Logits follow the real FP32 head calculation, reductions are FP64, and no
score relies on sampling, truncation, argmax of teacher as a label or KV.
Only two model logit slabs and small current-document state need be live.
"""
from __future__ import annotations

import argparse
import math
from collections.abc import Mapping

import torch
from torch.nn import functional as F


BANDS = {"0": (0, 1), "1_15": (1, 16), "16_63": (16, 64), "64_plus": (64, None)}
KL_NEGATIVE_TOL = 1e-10
MAX_LOGIT_DELTA = 1e-4
MAX_MEAN_BPT_DIFF = 1e-5
MAX_MEAN_KL_DIFF = 1e-7
POS_FIELDS = ("nll_nats", "kl_nats", "top1_ids", "target_logits", "log_z", "kl_negative_rounded")


def _require(ok, msg):
    if not ok:
        raise ValueError(msg)


def _positive_int(value, name):
    _require(type(value) is int and value > 0, f"invalid {name}")
    return value


def _ordered(mapping, reference):
    _require(isinstance(mapping, Mapping) and reference in mapping and all(
        isinstance(k, str) and k for k in mapping), "invalid candidate names or missing reference")
    return (reference, *(k for k in mapping if k != reference))


def _targets(target_ids, target_mask, n, vocab, device):
    ids = torch.as_tensor(target_ids, device=device)
    _require(ids.shape == (n,) and ids.dtype == torch.int64, "targets must be matched int64 [T]")
    if target_mask is None:
        positions = torch.arange(n, device=device, dtype=torch.int64)
    else:
        mask = torch.as_tensor(target_mask, device=device)
        _require(mask.shape == (n,) and mask.dtype == torch.bool, "target mask must be matched bool [T]")
        positions = torch.nonzero(mask, as_tuple=True)[0]
    _require(positions.numel() > 0, "no eligible target positions")
    chosen = ids[positions]
    _require(((chosen >= 0) & (chosen < vocab)).all().item(), "invalid ID on an eligible position")
    return positions, chosen


def _head_inputs(head, hidden_by_name, target_ids, target_mask, reference, vocab_size):
    keys = _ordered(hidden_by_name, reference)
    weight, bias = getattr(head, "weight", None), getattr(head, "bias", None)
    _require(isinstance(weight, torch.Tensor) and weight.ndim == 2 and weight.dtype == torch.float32
             and weight.device.type in ("cpu", "cuda") and all(weight.shape), "need a nonempty FP32 linear head")
    vocab, width = weight.shape
    if vocab_size is not None:
        _require(_positive_int(vocab_size, "vocab_size") == vocab, "head/config vocabulary mismatch")
    _require(bias is None or (isinstance(bias, torch.Tensor) and bias.shape == (vocab,)
                             and bias.device == weight.device and bias.dtype == weight.dtype),
             "head bias mismatch")
    ref = hidden_by_name[reference]
    _require(isinstance(ref, torch.Tensor) and ref.ndim == 2 and ref.shape[1] == width and ref.shape[0] > 0,
             "invalid reference hidden states")
    for k in keys:
        hidden = hidden_by_name[k]
        _require(isinstance(hidden, torch.Tensor) and hidden.shape == ref.shape and hidden.dtype == torch.float32
                 and hidden.device == weight.device, f"hidden state shape, dtype or device mismatch: {k}")
    if weight.is_cuda:
        _require(not torch.backends.cuda.matmul.allow_tf32 and torch.get_float32_matmul_precision() == "highest",
                 "V29 requires CUDA FP32 head GEMM without TF32")
    positions, chosen = _targets(target_ids, target_mask, ref.shape[0], vocab, weight.device)
    return keys, weight, bias, positions, chosen


def _round_valid_kl(raw):
    _require(torch.isfinite(raw).all().item(), "nonfinite KL")
    _require((raw >= -KL_NEGATIVE_TOL).all().item(), "KL is below the allowed numerical tolerance")
    rounded = raw < 0
    return torch.where(rounded, 0.0, raw), rounded


def _score_positions(head, hidden_by_name, target_ids, *, position_block, vocab_block,
                     target_mask, reference, vocab_size, observer=None):
    _positive_int(position_block, "position_block")
    _positive_int(vocab_block, "vocab_block")
    keys, weight, bias, positions, chosen = _head_inputs(head, hidden_by_name, target_ids, target_mask,
                                                          reference, vocab_size)
    n, vocab = int(positions.numel()), int(weight.shape[0])
    finite = torch.ones((), dtype=torch.bool, device=weight.device)
    pieces = {k: {} for k in keys}
    raw_kl = {k: [] for k in keys}
    for start in range(0, n, position_block):
        where = positions[start:start + position_block]
        labels = chosen[start:start + position_block]
        states = {k: hidden_by_name[k].index_select(0, where) for k in keys}
        old_max, old_norm, old_diff, top1, target_logit = {}, {}, {}, {}, {}

        def summarize(logits, k, lo, hi):
            finite.logical_and_(torch.isfinite(logits).all())
            if observer is not None:
                observer(k, where, lo, hi, logits)
            peak, loc = torch.max(logits, dim=-1)
            peak = peak.to(torch.float64)
            loc = loc + lo
            take = (labels >= lo) & (labels < hi)
            seen = logits.gather(1, (labels - lo).clamp(0, hi - lo - 1)[:, None])[:, 0].to(torch.float64)
            if lo:
                # Strict >: ties keep smallest ID from an earlier tile. Within
                # a tile torch.max returns the first index at the maximum.
                top1[k] = torch.where(peak > old_max[k], loc, top1[k])
                target_logit[k] = torch.where(take, seen, target_logit[k])
                next_max = torch.maximum(peak, old_max[k])
                shift = old_max[k] - next_max
            else:
                top1[k] = loc
                target_logit[k] = torch.where(take, seen, torch.nan)
                next_max = peak
                shift = torch.zeros_like(peak)
            return logits.to(torch.float64) - next_max[:, None], next_max, shift

        for lo in range(0, vocab, vocab_block):
            hi = min(lo + vocab_block, vocab)
            tile_w, tile_b = weight[lo:hi], None if bias is None else bias[lo:hi]
            x = F.linear(states[reference], tile_w, tile_b)
            p_centered, p_max, p_shift = summarize(x, reference, lo, hi)
            del x
            p_exp = torch.exp(p_centered)
            p_scale = torch.exp(p_shift)
            p_sum = p_exp.sum(dim=-1, dtype=torch.float64)
            if lo:
                p_sum.add_(old_norm[reference] * p_scale)

            for k in keys[1:]:
                x = F.linear(states[k], tile_w, tile_b)
                q_centered, q_max, q_shift = summarize(x, k, lo, hi)
                del x
                q_sum = torch.exp(q_centered).sum(dim=-1, dtype=torch.float64)
                diff = ((p_centered - q_centered) * p_exp).sum(dim=-1, dtype=torch.float64)
                if lo:
                    # Previously accumulated differences referred to old
                    # maxima for P and Q. Shift both offsets, then rescale
                    # the earlier teacher probability mass to the new P max.
                    diff.add_(p_scale * (old_diff[k] + (p_shift - q_shift) * old_norm[reference]))
                    q_sum.add_(old_norm[k] * torch.exp(q_shift))
                old_diff[k], old_norm[k], old_max[k] = diff, q_sum, q_max
                del q_centered
            old_norm[reference], old_max[reference] = p_sum, p_max
            del p_centered, p_exp

        p_lognorm = torch.log(old_norm[reference])
        for k in keys:
            log_normalizer = torch.log(old_norm[k])
            nll = log_normalizer - (target_logit[k] - old_max[k])
            if k == reference:
                kl = torch.zeros_like(nll)
            else:
                kl = old_diff[k] / old_norm[reference] + (log_normalizer - p_lognorm)
            raw_kl[k].append(kl)
            vals = {"nll_nats": nll, "top1_ids": top1[k], "target_logits": target_logit[k],
                    "log_z": old_max[k] + log_normalizer}
            for name, value in vals.items():
                pieces[k].setdefault(name, []).append(value)

    _require(finite.item(), "nonfinite eligible logit in full vocabulary")
    out = {"positions": positions.cpu(), "target_ids": chosen.cpu(), "vocab_size": vocab, "candidates": {}}
    for k in keys:
        vals = {name: torch.cat(part).cpu() for name, part in pieces[k].items()}
        _require(torch.isfinite(vals["nll_nats"]).all().item() and (vals["nll_nats"] >= 0).all().item(),
                 "invalid NLL from target or log normalization")
        kl, rounded = _round_valid_kl(torch.cat(raw_kl[k]).cpu())
        out["candidates"][k] = {**vals, "kl_nats": kl, "kl_negative_rounded": rounded}
    return out


@torch.inference_mode()
def score_positions(head, hidden_by_name, target_ids, *, position_block=64, vocab_block=8192,
                    target_mask=None, reference="original", vocab_size=None):
    """Return CPU position-level metric tensors; no dense logits retained."""
    weight = getattr(head, "weight", None)
    device_type = weight.device.type if isinstance(weight, torch.Tensor) else "cpu"
    with torch.autocast(device_type, enabled=False):
        return _score_positions(head, hidden_by_name, target_ids, position_block=position_block,
                                vocab_block=vocab_block, target_mask=target_mask, reference=reference,
                                vocab_size=vocab_size)


def _summary(score, teacher, target_ids, mask):
    nll = float(score["nll_nats"][mask].sum(dtype=torch.float64).item())
    return {"n_targets": int(mask.sum().item()), "sum_nll_nats": nll, "sum_bits": nll / math.log(2.0),
            "sum_kl_nats": float(score["kl_nats"][mask].sum(dtype=torch.float64).item()),
            "top1_correct": int((score["top1_ids"][mask] == target_ids[mask]).sum().item()),
            "top1_agreement": int((score["top1_ids"][mask] == teacher["top1_ids"][mask]).sum().item()),
            "kl_negative_rounded": int(score["kl_negative_rounded"][mask].sum().item())}


def score_hidden(head, hidden_by_name, target_ids, *, position_block=64, vocab_block=8192,
                 target_mask=None, reference="original", vocab_size=None):
    """Return one document as JSON-compatible raw sums and target counts."""
    out = score_positions(head, hidden_by_name, target_ids, position_block=position_block,
                          vocab_block=vocab_block, target_mask=target_mask, reference=reference,
                          vocab_size=vocab_size)
    n = out["positions"].numel()
    target_ids = out["target_ids"]
    ref = out["candidates"][reference]
    all_positions = torch.ones_like(target_ids, dtype=torch.bool)
    summaries = {}
    for key, score in out["candidates"].items():
        row = _summary(score, ref, target_ids, all_positions)
        bands = {}
        for band, (lo, hi) in BANDS.items():
            sel = out["positions"] >= lo
            if hi is not None:
                sel = sel & (out["positions"] < hi)
            bands[band] = _summary(score, ref, target_ids, sel)
        summaries[key] = {**row, "bands": bands}
    return {"n_targets": n, "vocab_size": out["vocab_size"], "candidates": summaries}


@torch.inference_mode()
def dense_score_positions(logits_by_name, target_ids, *, target_mask=None, reference="original"):
    """Independent, dense CPU/FP64 reference for toy/smoke tests only."""
    keys = _ordered(logits_by_name, reference)
    ref = logits_by_name[reference]
    _require(isinstance(ref, torch.Tensor) and ref.ndim == 2 and all(ref.shape), "invalid dense logits")
    n, vocab = ref.shape
    positions, target = _targets(target_ids, target_mask, n, vocab, torch.device("cpu"))
    scores = {}
    for key in keys:
        a = logits_by_name[key]
        _require(isinstance(a, torch.Tensor) and a.shape == (n, vocab) and a.is_floating_point(),
                 f"dense logit shape/dtype mismatch: {key}")
        x = a.index_select(0, positions.to(a.device)).to(device="cpu", dtype=torch.float64)
        _require(torch.isfinite(x).all().item(), "nonfinite dense logits")
        lp = torch.log_softmax(x, dim=-1)
        if key == reference:
            p = lp
            kl = torch.zeros_like(target, dtype=torch.float64)
        else:
            kl = (torch.exp(p) * (p - lp)).sum(dim=-1, dtype=torch.float64)
        kl, rounded = _round_valid_kl(kl)
        take = target[:, None]
        scores[key] = {"nll_nats": -lp.gather(1, take)[:, 0], "kl_nats": kl, "top1_ids": x.argmax(dim=-1),
                       "target_logits": x.gather(1, take)[:, 0], "log_z": torch.logsumexp(x, dim=-1),
                       "kl_negative_rounded": rounded}
    return {"positions": positions, "target_ids": target, "vocab_size": vocab, "candidates": scores}


@torch.inference_mode()
def smoke_parity(head, hidden_by_name, target_ids, dense_logits_by_name=None, *, reference="original",
                 target_mask=None, position_block=64, vocab_block=8192, vocab_size=None):
    """Compare every smoke logit to normal full head and independently reduce.

    Provide normal full-model dense logits for the actual cache equivalence
    check; omitting them tests only head arithmetic against head(hidden).
    """
    provided = dense_logits_by_name is not None
    keys, weight, _, positions, _ = _head_inputs(head, hidden_by_name, target_ids, target_mask,
                                                 reference, vocab_size)
    _require(positions.numel() <= 32, "full-vocabulary parity limited to at most 32 eligible smoke positions")
    with torch.autocast(weight.device.type, enabled=False):
        if not provided:
            _require(positions.numel() == len(hidden_by_name[reference]),
                     "use a preselected tiny smoke input when dense native logits are unavailable")
            dense_logits_by_name = {k: head(hidden_by_name[k]) for k in keys}
        _require(isinstance(dense_logits_by_name, Mapping) and set(dense_logits_by_name) == set(keys),
                 "dense smoke variants must exactly match all tested hidden variants")
        expected = dense_score_positions(dense_logits_by_name, target_ids, target_mask=target_mask,
                                         reference=reference)
        _require(expected["vocab_size"] == int(weight.shape[0]), "dense smoke vocabulary mismatch")
        peak = {key: torch.zeros((), dtype=torch.float64, device=weight.device) for key in keys}

        def check_block(k, where, lo, hi, logits):
            dense = dense_logits_by_name[k]
            chunk = dense[:, lo:hi].index_select(0, where.to(dense.device)).to(weight.device, torch.float64)
            err = (logits.to(torch.float64) - chunk).abs().amax()
            peak[k] = torch.maximum(peak[k], err)

        actual = _score_positions(head, hidden_by_name, target_ids, position_block=position_block,
                                  vocab_block=vocab_block, target_mask=target_mask, reference=reference,
                                  vocab_size=vocab_size, observer=check_block)
    _require(torch.equal(expected["positions"], actual["positions"]) and
             torch.equal(expected["target_ids"], actual["target_ids"]), "smoke position order mismatch")
    stats = {}
    for k in keys:
        a, b = actual["candidates"][k], expected["candidates"][k]
        logit = float(peak[k].item())
        bpt = float((a["nll_nats"].mean() - b["nll_nats"].mean()).abs().item()) / math.log(2.0)
        kl = float((a["kl_nats"].mean() - b["kl_nats"].mean()).abs().item())
        _require(logit <= MAX_LOGIT_DELTA and bpt <= MAX_MEAN_BPT_DIFF and kl <= MAX_MEAN_KL_DIFF and
                 torch.equal(a["top1_ids"], b["top1_ids"]),
                 f"normal full-head/cache parity failed for {k}: logit={logit:g}, BPT={bpt:g}, KL={kl:g}")
        stats[k] = {"max_abs_logit": logit, "max_mean_bpt_delta": bpt, "mean_kl_delta": kl,
                    "argmax_equal": True}
    return {"n_targets": int(actual["positions"].numel()), "vocab_size": actual["vocab_size"],
            "native_logits_provided": provided, "candidates": stats}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", required=True)
    parser.parse_args(argv)
    import unittest
    if __package__:
        from . import test_metrics29 as test_module
    else:
        import test_metrics29 as test_module
    res = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(test_module))
    return 0 if res.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
