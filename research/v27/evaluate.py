"""V27 measurement helpers; no fit code, weights download, or access to credentials.

Each short document is evaluated independently in one unpadded window. Input:
[EOS, t0, ..., t(n-2)]; targets [t0, ..., t(n-1)]; no synthetic EOS target.
BPT is bits per real predicted TOKEN; BPB is bits per round-tripped UTF-8 byte.
Scalar EX is relative SQUARED Frobenius error of the weight-only projection on
*original model* inputs. Sum across the full input width BEFORE squaring.
The deployment language test casts reloaded float32 weights to model dtype.
"""
import contextlib
from collections import Counter
import hashlib
import json
import math
import os
import struct
import sys
import time


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _ids_digest(ids):
    return hashlib.sha256(struct.pack("<%dI" % len(ids), *ids)).hexdigest()


def prepare_records(tokenizer, documents, *, max_input_tokens=512):
    """Freeze document-level tokenization with no truncation; may accept a corpus mapping."""
    eos = tokenizer.eos_token_id
    _check(isinstance(eos, int) and eos >= 0, "missing or ambiguous EOS prefix")
    if isinstance(documents, dict):
        documents = documents['documents']
    out, seen = [], set()
    for d in documents:
        ident, lang, text = d['id'], d['lang'], d['text']
        _check(isinstance(ident, str) and ident and ident not in seen, "empty/duplicate document ID")
        _check(lang in ('ru', 'en') and isinstance(text, str) and text, "missing language/text")
        raw = text.encode('utf-8')
        ids = list(tokenizer.encode(text, add_special_tokens=False))
        _check(0 < len(ids) <= max_input_tokens, "empty/oversized document: " + ident)
        _check(all(type(i) is int and i >= 0 for i in ids), "invalid token IDs")
        _check(not set(ids).intersection(getattr(tokenizer, 'all_special_ids', (eos,))),
               "document contains a special token: " + ident)
        decoded = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        _check(decoded.encode('utf-8') == raw, "tokenization did not round-trip: " + ident)
        seq = [eos] + ids
        out.append(dict(id=ident, source_id=d.get('source_id', ident), lang=lang,
                        split=d.get('split'), ids=seq, utf8_bytes=len(raw),
                        text_sha256=hashlib.sha256(raw).hexdigest(), ids_sha256=_ids_digest(seq)))
        seen.add(ident)
    _check(out, "empty corpus")
    return out


def memory_snapshot(device):
    """Process RSS/peak when exposed; CUDA allocator only for the requested CUDA device."""
    import torch
    d = dict(cpu_rss_bytes=None, cpu_process_peak_rss_bytes=None)
    try:
        import psutil
        info = psutil.Process(os.getpid()).memory_info()
        d['cpu_rss_bytes'] = int(info.rss)
        if hasattr(info, 'peak_wset'):
            d['cpu_process_peak_rss_bytes'] = int(info.peak_wset)
    except (ImportError, OSError):
        pass
    if sys.platform.startswith("linux"):
        import resource
        d['cpu_process_peak_rss_bytes'] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024
    dev = torch.device(device)
    d.update(device=str(dev), cuda_peak_allocated_bytes=None, cuda_peak_reserved_bytes=None)
    if dev.type == 'cuda':
        torch.cuda.synchronize(dev)
        d.update(cuda_peak_allocated_bytes=int(torch.cuda.max_memory_allocated(dev)),
                 cuda_peak_reserved_bytes=int(torch.cuda.max_memory_reserved(dev)))
    return d


def _device(model):
    return next(model.parameters()).device


def _validate_records(records):
    _check(records and len({r['id'] for r in records}) == len(records), "empty/duplicate records")
    for r in records:
        _check(r['lang'] in ('en', 'ru') and len(r['ids']) >= 2 and r['utf8_bytes'] > 0,
               "invalid record metadata")
        _check(r['ids_sha256'] == _ids_digest(r['ids']), "frozen token ID list changed")


def calibration_rarity(records):
    """Freeze separate RU/EN cohorts from calibration-only target counts, not a global ID rarity.

    Every scored token goes to exactly one bucket: unseen in same-language
    calibration (0), rare (1..2), or frequent (3+). Prefix is never counted.
    """
    _validate_records(records)
    _check(all(r.get('split') == 'calibration' for r in records), "rarity requires calibration-only records")
    langs=sorted(set(r['lang'] for r in records))
    out={}
    for lang in langs:
        counts=Counter(t for r in records if r['lang']==lang for t in r['ids'][1:])
        out[lang]=dict(rare=sorted(k for k,n in counts.items() if n<=2),
                       frequent=sorted(k for k,n in counts.items() if n>=3))
    return out


def _canonical_rare(rare_ids):
    if not isinstance(rare_ids, dict):
        return sorted(set(rare_ids))
    result={}
    for lang,groups in rare_ids.items():
        _check(lang in ('ru','en') and set(groups)=={'rare','frequent'},'invalid calibration cohort')
        a,b = sorted(set(groups['rare'])),sorted(set(groups['frequent']))
        _check(not set(a).intersection(b) and all(type(i) is int and i>=0 for i in a+b),
               'overlapping/invalid exact calibration token IDs')
        result[lang]={'rare':a,'frequent':b}
    return result


def _projection(model, name):
    import torch
    mod = model.get_submodule(name)
    _check(isinstance(mod, torch.nn.Linear) and mod.weight.ndim == 2, "not a Linear projection: " + name)
    return mod


def capture_inputs(model, projections, records):
    """Return {projection:{doc_id:CPU tensor [T,input_width]}} at original precision."""
    import torch
    _validate_records(records)
    _check(not model.training and projections and len(set(projections)) == len(projections),
           "model must be in eval; unique projection names required")
    caps = {n:{} for n in projections}
    handles = []
    current = None
    def hook(name):
        def pre(mod, args):
            x = args[0]
            _check(x.shape == (1, len(current['ids'])-1, mod.in_features), "wrong input shape: " + name)
            _check(current['id'] not in caps[name], "projection repeated within a document")
            caps[name][current['id']] = x.detach()[0].to(device='cpu', copy=True).contiguous()
        return pre
    try:
        for n in projections:
            handles.append(_projection(model,n).register_forward_pre_hook(hook(n)))
        # The Qwen backbone emits the same internal activations without allocating vocabulary logits.
        backbone = getattr(model, 'model', model)
        with torch.inference_mode():
            for current in records:
                ids = torch.tensor([current['ids'][:-1]], device=_device(model), dtype=torch.long)
                backbone(input_ids=ids, use_cache=False)
                _check(all(current['id'] in caps[n] for n in projections), "missing capture")
    finally:
        for h in handles:
            h.remove()
    return caps


def _relative(n,d):
    return float(n)/float(d) if d > 0 else None


@contextlib.contextmanager
def _full_fp32_math(device):
    import torch
    on_cuda = torch.device(device).type == 'cuda'
    if on_cuda:
        old = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        if on_cuda:
            torch.backends.cuda.matmul.allow_tf32 = old


def projection_scores(weight, recon, captures, records, *, device=None, row_chunk=512):
    """Weight and reconstruction shape [out,in]. EX = sum ||(W'-W)x||² / sum ||Wx||².
    Bias is excluded on both sides. FP32 matmul (GPU, TF32 off) or FP64 (CPU);
    sums of squares in FP64. No summing per-input-tile errors or document ratios.
    """
    import torch
    _validate_records(records)
    _check(row_chunk > 0 and set(captures) == {r['id'] for r in records}, "bad row chunk/capture set")
    dev = torch.device(device if device is not None else getattr(weight, 'device', 'cpu'))
    dtype = torch.float32 if dev.type == 'cuda' else torch.float64
    w, h = torch.as_tensor(weight).detach(), torch.as_tensor(recon).detach()
    _check(w.ndim == 2 and w.shape == h.shape, "projection weight shape mismatch")
    result = {}
    with torch.inference_mode(), _full_fp32_math(dev):
        w = w.to(device=dev, dtype=dtype)
        delta = h.to(device=dev, dtype=dtype) - w
        for r in records:
            x = captures[r['id']].to(device=dev, dtype=dtype)
            _check(x.shape == (len(r['ids'])-1, w.shape[1]), "bad captured X shape")
            # Chunk output rows only; each matmul always consumes the entire input dimension.
            acc = torch.zeros(2, dtype=torch.float64, device=dev)
            for start in range(0, w.shape[0], row_chunk):
                sl = slice(start, start+row_chunk)
                acc[0] += (x @ delta[sl].T).double().square().sum()
                acc[1] += (x @ w[sl].T).double().square().sum()
            n,d = acc.tolist()
            _check(math.isfinite(n) and math.isfinite(d), "nonfinite projection score")
            result[r['id']] = dict(sse=n,energy=d,ex=_relative(n,d),lang=r['lang'],
                                    source_id=r['source_id'],n_positions=len(x))
    def combine(rows):
        rows=list(rows)
        n,d = math.fsum(y['sse'] for y in rows), math.fsum(y['energy'] for y in rows)
        return dict(sse=n,energy=d,ex=_relative(n,d),n_documents=len(rows),
                    n_positions=sum(y['n_positions'] for y in rows))
    return dict(by_doc=result, by_lang={lang:combine(v for v in result.values() if v['lang']==lang)
                                        for lang in sorted({r['lang'] for r in records})},
                all=combine(result.values()), bias_included=False, math_dtype=str(dtype))


def _stats(bits, n, hits, agreement=None, n_bytes=None):
    d=dict(n_tokens=n, bits=bits, correct_top1=hits, bpt=_relative(bits,n),
           accuracy=_relative(hits,n))
    if agreement is not None:
        d.update(agree_with_reference_top1=agreement, agreement=_relative(agreement,n))
    if n_bytes is not None:
        d.update(utf8_bytes=n_bytes, bpb=_relative(bits,n_bytes))
    return d


def _sumstats(rows):
    rows=list(rows)
    return _stats(math.fsum(r['bits'] for r in rows), sum(r['n_tokens'] for r in rows),
                  sum(r['correct_top1'] for r in rows),
                  sum(r['agree_with_reference_top1'] for r in rows) if rows and 'agreement' in rows[0] else None,
                  sum(r['utf8_bytes'] for r in rows) if rows and 'utf8_bytes' in rows[0] else None)


def _score(model, records, rare_ids, base_by_doc=None):
    import torch
    import torch.nn.functional as F
    _validate_records(records)
    _check(not model.training, "call model.eval() before scoring")
    cohorts=_canonical_rare(rare_ids)
    calibrated=isinstance(cohorts,dict)
    if calibrated:
        _check(all(r['lang'] in cohorts for r in records), 'scoring language missing from calibration')
        subsets={l:(set(g['rare']),set(g['frequent'])) for l,g in cohorts.items()}
    else:
        fixed_rare=set(cohorts)
    device=_device(model); before=memory_snapshot(device); tic=time.perf_counter()
    by_doc={}
    with torch.inference_mode():
        for r in records:
            key=r['id']
            seq=torch.tensor(r['ids'], device=device, dtype=torch.long)
            logits=model(input_ids=seq[:-1][None],use_cache=False).logits[0]
            _check(logits.ndim==2 and logits.shape[0]==len(seq)-1, "bad logit geometry")
            ref=None
            if base_by_doc is not None:
                b=base_by_doc[key]
                _check(b['ids_sha256']==r['ids_sha256'] and b['lang']==r['lang'] and
                       b['text_sha256']==r['text_sha256'] and b['utf8_bytes']==r['utf8_bytes'],
                       "paired comparison token/text mismatch")
                ref=b['pred_ids']
                _check(len(ref)==len(seq)-1, "baseline prediction length changed")
            nll=[]; predictions=[]
            for j in range(0,logits.shape[0],32):
                f=logits[j:j+32].float()
                nll.extend(F.cross_entropy(f,seq[1+j:1+j+len(f)],reduction='none').double().cpu().tolist())
                predictions.extend(f.argmax(-1).cpu().tolist())
            _check(all(math.isfinite(z) for z in nll), "nonfinite token NLL")
            targets=r['ids'][1:]
            rare,frequent = subsets[r['lang']] if calibrated else (fixed_rare,set())
            def subtotal(idx,byte_count=None):
                return _stats(math.fsum(nll[i] for i in idx)/math.log(2),len(idx),
                              sum(predictions[i]==targets[i] for i in idx),
                              sum(predictions[i]==ref[i] for i in idx) if ref is not None else None,byte_count)
            row=subtotal(range(len(targets)),r['utf8_bytes'])
            row.update(lang=r['lang'],source_id=r['source_id'],ids_sha256=r['ids_sha256'],
                       text_sha256=r['text_sha256'],pred_ids=predictions,
                       rare=subtotal([i for i,y in enumerate(targets) if y in rare]),
                       other=subtotal([i for i,y in enumerate(targets) if y not in rare]))
            if calibrated:
                row.update(unseen=subtotal([i for i,y in enumerate(targets) if y not in rare and y not in frequent]),
                           frequent=subtotal([i for i,y in enumerate(targets) if y in frequent]))
            by_doc[key]=row
            del f,logits
    def combine(rows):
        rows=list(rows)
        z=_sumstats(rows)
        z.update(rare=_sumstats([r['rare'] for r in rows]),other=_sumstats([r['other'] for r in rows]),
                 n_documents=len(rows))
        if calibrated:
            z.update(unseen=_sumstats([r['unseen'] for r in rows]),
                     frequent=_sumstats([r['frequent'] for r in rows]))
        return z
    after=memory_snapshot(device)
    return dict(by_doc=by_doc,by_lang={lang:combine(v for v in by_doc.values() if v['lang']==lang)
                                       for lang in sorted({r['lang'] for r in records})},
                all=combine(by_doc.values()),rare_ids=cohorts,
                memory_before=before,memory_after=after,wall_seconds=time.perf_counter()-tic)


def score_reference(model,records,*,rare_ids=()):
    return _score(model,records,rare_ids)


@contextlib.contextmanager
def patched_weights(model, mapping):
    """Swap exactly the requested untied Linear.weight objects; restore even on failure."""
    import torch
    _check(mapping and not model.training, "missing mapping or model not in eval")
    old={}
    try:
        with torch.no_grad():
            for name, value in mapping.items():
                m=_projection(model,name); p=m.weight
                _check(not any(o[1] is p for o in old.values()),"aliased patches are forbidden")
                _check(sum(q is p for _,q in model.named_parameters(remove_duplicate=False))==1,
                       "shared projection storage not supported")
                orig_version=None if p.is_inference() else p._version
                new=torch.as_tensor(value).detach()
                _check(new.shape==p.shape, "bad reconstruction shape")
                new=new.to(dtype=p.dtype,device=p.device,copy=True).contiguous()
                _check(torch.isfinite(new).all().item(),"nonfinite reconstruction after cast")
                old[name]=(m,p,orig_version)
                m.weight=torch.nn.Parameter(new,requires_grad=False)
        yield
    finally:
        for m,p,version in reversed(list(old.values())):
            m.weight=p
        for m,p,version in old.values():
            if m.weight is not p or (version is not None and p._version!=version):
                raise RuntimeError("original model did not restore")


def patched_lm_scores(model,mapping,records,baseline,*,rare_ids=()):
    """Score only the caller's patched tensors, with exactly the same prefixes and rare mask."""
    _check(baseline['rare_ids']==_canonical_rare(rare_ids),"rare-ID cohort changed")
    _check(set(baseline['by_doc'])=={r['id'] for r in records},"baseline document set changed")
    with patched_weights(model,mapping):
        z=_score(model,records,rare_ids,baseline['by_doc'])
    z.update(projections=list(mapping),restored_original_parameters=True)
    for key in ('all','by_lang','by_doc'):
        zs={0:z[key]} if key=='all' else z[key]
        bs={0:baseline[key]} if key=='all' else baseline[key]
        for j,r in zs.items():
            for metric in ('bpt','bpb','accuracy'):
                r['delta_'+metric]=r[metric]-bs[j][metric]
    return z


if __name__ == '__main__':
    import pathlib, unittest
    if sys.argv[1:] != ['--self-test']:
        raise SystemExit('Usage: python -B v27/evaluate.py --self-test')
    suite=unittest.defaultTestLoader.discover(str(pathlib.Path(__file__).parent),'test_evaluate_v27.py')
    raise SystemExit(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())
