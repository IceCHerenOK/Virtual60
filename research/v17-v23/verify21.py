"""Regression tests for the deployable grouped model and the training surrogate."""
from runtime21 import *
import json,itertools
def checksum_tests():
    s=Spec('direct',16)
    m=Model(s)
    raw=pack(m)
    assert len(raw)==64+CORE_N*2+s.bank_bytes
    for pos in (0,7,9,13,16,24,32,63,64,1000,len(raw)-1):
        try:unpack(raw[:pos]+bytes([raw[pos]^1])+raw[pos+1:])
        except ValueError:pass
        else:raise AssertionError(pos)
    for bad in (b'',raw[:60],raw[:-1],raw+b'0'):
        try:unpack(bad)
        except ValueError:pass
        else:raise AssertionError
    try:Packed(raw,'cpu',False,source=lang21.emit('factor',16,s.h))
    except ValueError:pass
    else:raise AssertionError
def gradient_test():
    # For a linear loss the surrogate must equal the exact loss difference
    # after flipping a bit, multiplied by its direction.
    for name in ('direct','factor','tree'):
        for g in (4,16,64):
            s=Spec(name,g,32)
            b=TrainBank(s)
            w=b()
            grad=t.randn_like(w)
            loss=(w*grad).sum()
            loss.backward()
            with t.no_grad():
                codes=b.byte_codes()
                folded=addresses(codes,s).long()
                assert t.equal(w,b.book[folded].reshape_as(w))
                ref=t.zeros_like(b.book)
                ref.index_add_(0,folded.flatten(),grad.reshape(-1,g))
                assert t.allclose(b.book.grad,ref)
                for i,j in itertools.product({0,s.num_codes//2,s.num_codes-1,6*s.c-1},(0,4,7)):
                    tmp=codes.clone()
                    tmp[i]^=1<<j
                    diff=(b.book[addresses(tmp,s).long()].reshape_as(w)-w)*grad
                    expected=diff.sum()*(1 if b.z[i,j]<=0 else -1)
                    t.testing.assert_close(expected,b.z.grad[i,j],atol=2e-5,rtol=3e-5)
@t.inference_mode()
def native_test():
    r=[]
    for s in [Spec(l,g,32) for l in LAYOUTS[2:] for g in (4,8,16,32,64)]+[Spec('dense',16,18)]+[Spec('scalar',b,70) for b in (1,2,4)]:
        m=Model(s).eval()
        raw=pack(m)
        _,_,fp,codes=unpack(raw)
        ref=explicit(raw)
        ids=t.randint(64,(3,64))
        gpu=Packed(raw,'cuda',False)
        logits=ref(ids)
        if s.grouped:
            plan=lang21.parse(lang21.emit(s.layout,s.g,s.h))
            assert np.array_equal(ref.w.numpy(),plan.expand(fp,codes))
            cpu=Packed(raw,'cpu',False)
            t.testing.assert_close(cpu(ids),logits,atol=3e-5,rtol=3e-5)
        if s.layout=='scalar':
            z,scale=scalar_parts(m.bank.w,s.g)
            t.testing.assert_close(ref.w,scalar_values(z,scale.half().float(),s.g),atol=0,rtol=0)
        got=gpu(ids.cuda()).cpu()
        t.testing.assert_close(got,logits,atol=4e-5,rtol=4e-5)
        # Causality: later symbols must not alter earlier predictions.
        ids2=ids.clone()
        ids2[:,33:]=(ids2[:,33:]+1)%64
        t.testing.assert_close(got[:,:33],gpu(ids2.cuda()).cpu()[:,:33],atol=1e-6,rtol=1e-6)
        assert gpu.memory()['ffn']==s.bank_bytes
        r.append(dict(name=s.key,max_error=(got-logits).abs().max().item()))
    return r
@t.inference_mode()
def checkpoint_tests(folder):
    results=[]
    for f in sorted(folder.glob('*.bin')):
        raw=f.read_bytes()
        meta=json.loads(f.with_suffix('.json').read_bytes())
        assert digest(raw)==meta['sha']
        s,trunk,fp,codes=unpack(raw)
        native=Packed(raw,'cuda',False)
        expanded=explicit(raw,'cuda')
        ids=t.randint(0,64,(6,64),device='cuda')
        a=native(ids)
        b=expanded(ids)
        err=float((a-b).abs().max())
        t.testing.assert_close(a,b,atol=3e-4,rtol=1e-4)
        if s.grouped:
            plan=native.plan
            assert np.array_equal(plan.expand(fp,codes),expanded.w.cpu().numpy())
            x=np.random.default_rng(42).standard_normal((11,64)).astype('f')
            for i in range(3):
                y=plan.pair(x,fp,codes,i)
                z=native.ff(t.tensor(x,device='cuda'),i).cpu().numpy()
                np.testing.assert_allclose(z,y,atol=2e-4,rtol=2e-4)
        results.append(dict(file=f.name,max_abs=err,bytes=len(raw)))
    assert results
    return results
def digest(b):return hashlib.sha256(b).hexdigest()
if __name__=='__main__':
    t.set_num_threads(2)
    t.manual_seed(211)
    checksum_tests()
    gradient_test()
    r=native_test()
    print('PASS corruption, gradients, bit packing, causal masks, CPU/CUDA checks',len(r),max(x['max_error'] for x in r))
    if len(sys.argv)>1:
        folder=ROOT21/sys.argv[1]
        ck=checkpoint_tests(folder)
        print('checkpoints',len(ck),'max abs',max(x['max_abs'] for x in ck))
        (folder/'verify.json').write_text(json.dumps(dict(synthetic=r,models=ck),indent=2))
