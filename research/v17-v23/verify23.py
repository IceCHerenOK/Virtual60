"""Audit every trained checkpoint before opening the three V23 test sets."""
from model23 import *
import runtime23
from prove23 import perturb
import sys

def verify_training(meta):
    history=meta['history']
    grid=[(rate,epoch) for rate in (.0015,.005,.015) for epoch in range(1,6)]
    assert meta['epochs']==5 and meta['rates']==[.0015,.005,.015]
    assert [(r['rate'],r['epoch']) for r in history]==grid
    assert meta['best']==min(history,key=lambda item:item['bpc'])
    assert meta['bytes']==4*SIZES[meta['kind']]

def denominators(h,M,diag):
    """Track the pre-division denominator on each axis and cross-check norms."""
    v=t.einsum('rikj,bij->ibrk',M,1+h.view(-1,10,8))
    if diag:
        z=v.square()
        g=z.mean(-1)
        T=(z*excluded_products(g).unsqueeze(-1)).sum(2)
    else:
        g=(v@v.transpose(2,3))/8
        T=(v*(excluded_products(g)@v)).sum(2)
    den=T.sum(-1)
    want=8*g.prod(0).flatten(1).sum(-1)
    assert (den>0).all() and (want>0).all()
    rel=(den/want-1).abs()
    assert t.isfinite(rel).all() and rel.max()<1e-4
    return dict(min_scaled_denominator=float(den.min()),max_scaled_denominator=float(den.max()),
                max_relative_denominator_error=float(rel.max()))

@t.inference_mode()
def verify(folder):
    t.set_num_threads(2)
    t.manual_seed(230)
    dev=device_data(make_train()[1])
    ids=t.cat([dev[0][:8192],t.randint(64,(1024,9),device='cuda'),
               t.zeros((1,9),device='cuda',dtype=t.long),t.full((1,9),63,device='cuda',dtype=t.long)])
    rows=[]
    for seed in range(5):
        for kind in (*NAMES,'gru'):
            raw,meta=checkpoint(kind,seed,folder.name)
            verify_training(meta)
            ref=load(kind,raw,'cuda')
            model=load(kind,raw,'cuda',native=True)
            scores=score(model,dev)
            assert abs(meta['best']['bpc']-scores[0])<0.0002,(kind,seed,scores)
            got=model(ids)
            expected=ref(ids)
            t.testing.assert_close(got,expected,atol=.0002,rtol=.0001)
            row=dict(kind=kind,seed=seed,sha=meta['sha'],val=scores,windows=len(ids),
                     max_logit_error=(got-expected).abs().max().item(),
                     argmax_disagreements=int((got.argmax(-1)!=expected.argmax(-1)).sum()))
            if kind in ('kron','diag'):
                h=model.hidden(ids)
                row.update(denominators(h,model.M,kind=='diag'))
                z=model.features(h)
                exact=contract(1+h.double().view(-1,10,8),model.M.double(),kind=='diag').flatten(1)
                t.testing.assert_close(z.double(),exact,atol=2e-5,rtol=1e-5)
                row.update(max_pool_error=float((z.double()-exact).abs().max()),
                           max_sum_error=float(z.reshape(-1,10,8).sum(2).abs().max()))
            if kind=='kron':
                portable=runtime23.Model(seed,folder=folder)
                assert ALPHABET==runtime23.ALPHABET
                sub=ids[::197]
                texts=[''.join(ALPHABET[i] for i in v) for v in sub.tolist()]
                portable_z=np.array([portable.logits(text) for text in texts])
                gold=load(kind,raw).double()(sub.cpu()).numpy()
                np.testing.assert_allclose(portable_z,gold,atol=1e-10,rtol=1e-10)
                gpu=model(sub).cpu().numpy()
                np.testing.assert_allclose(gpu,portable_z,atol=.001,rtol=.0001)
                op=runtime23.operator_stats(portable.M)
                np.testing.assert_allclose(portable.plan.inner(portable.M,portable.M),op['frobenius_squared'],rtol=1e-12)
                row.update(operator=op,portable_error=float(np.max(abs(portable_z-gold))),
                           portable_gpu_error=float(np.max(abs(portable_z-gpu))),
                           perturbation=perturb(portable,'To be, or'))
            rows.append(row)
            print(kind,seed,row['max_logit_error'],row.get('max_pool_error'),flush=True)
    assert len(rows)==25
    (folder/'verified.json').write_text(json.dumps(rows,indent=2,allow_nan=False))

if __name__=='__main__':verify(OUT/sys.argv[1])
