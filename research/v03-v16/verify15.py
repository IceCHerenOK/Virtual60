from stream15 import *
from stream13 import DenseCache
from statistics import median
@t.inference_mode()
def run():
    ids=study()[:256].cuda().view(4,L)
    for seed in range(3):
        m,net,th=load15(seed)
        cache=Guided(m,net,th)
        ps=t.stack(list(m.passes(ids)),2).flatten(0,1)
        obs=observe(net,ps.unbind(1))
        last,take=decide(obs,th)
        idx=t.arange(len(ps),device='cuda')
        ref=ps[idx,take]
        res=[]
        for seq in ids:
            cache.used=0
            res.extend(cache.push(v.view(1,1)) for v in seq)
            cache.prefill(seq[None,:-1])
            t.testing.assert_close(cache.push(seq[-1:].view(1,1))[0],res[-1][0],rtol=1e-4,atol=1e-4)
        actual=t.stack([r[0] for r in res])
        assert t.equal(t.tensor([r[1] for r in res],device='cuda'),2*last+2)
        assert t.equal(t.tensor([r[2] for r in res],device='cuda'),last!=take)
        t.testing.assert_close(ref,actual,atol=1e-4,rtol=1e-4)
        t.testing.assert_close(t.tensor([r[3] for r in res],device='cuda'),obs[idx,take,0],atol=1e-4,rtol=1e-4)
        print(seed,'max error',float((actual-ref).abs().max()),'rollbacks',int((last!=take).sum()),flush=True)
        for label,s,args in [('fixed4',Stream(m),(4,)),('critic',cache,()),('dense',DenseCache(read('dense',seed)),())]:
            def once():
                s.used=0
                return [s.push(token,*args) for token in ids[:1].split(1,1)]
            once()
            t.cuda.synchronize()
            times=[]
            for _ in range(3):
                start=time.perf_counter()
                results=once()
                t.cuda.synchronize()
                times.append(1000*(time.perf_counter()-start)/L)
            print(seed,label,median(times),s.buf.nbytes,sum(r[1] for r in results)/L,flush=True)
run()
