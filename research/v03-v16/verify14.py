from stream14 import *
from stream13 import DenseCache,Cache
from statistics import median
@t.inference_mode()
def verify():
    m=reload14('full',0)
    ids=novel()[:64].cuda()[None]
    t.manual_seed(77)
    for cell in m.cells:
        h=t.randn(7,64,device='cuda')
        g=t.randn(7,8,device='cuda').tanh()
        dense=cell.up.weight[:,16:]@t.diag_embed(g)@cell.low.weight
        ref=(dense@h[:,:,None]).squeeze(-1)
        actual=F.linear(g*cell.low(h),cell.up.weight[:,16:])
        t.testing.assert_close(actual,ref,rtol=1e-4,atol=2e-6)
    print('rank-8 check passed')
    alt=ids.clone()
    alt[:,32:]=(alt[:,32:]+13)%64
    t.testing.assert_close(m(ids)[:,:32],m(alt)[:,:32],atol=3e-5,rtol=1e-5)
    print('causality passed')
    for label,cache,opts in [('dense12',DenseCache(read('dense',0)),()),('loop13',Cache(restore(10,0)),(10,float(Path('v13/th0.txt').read_text()))),('two',Stream(m),(2,)),('four',Stream(m),(4,)),('eight',Stream(m),(8,)),('auto',Stream(m),(8,threshold('full',0))),('strict',Stream(m),(8,.04))]:
        def run():
            cache.used=0
            return [cache.push(x,*opts) for x in ids.split(1,1)]
        rows=run()
        if isinstance(cache,Stream):
            preds=list(m.passes(ids,opts[0]))
            ref=preds[-1]
            if len(opts)==2:
                for j in (2,1):ref=t.where((change(preds[j-1],preds[j])<=opts[1])[...,None],preds[j],ref)
            y=t.stack([r[0] for r in rows])
            t.testing.assert_close(y,ref[0],rtol=.0001,atol=.0001)
            cache.prefill(ids[:,:-1])
            t.testing.assert_close(cache.push(ids[:,-1:],*opts)[0],ref[0,-1],rtol=.0001,atol=.0001)
        t.cuda.synchronize()
        times=[]
        for _ in range(5):
            start=time.perf_counter()
            run()
            t.cuda.synchronize()
            times.append((time.perf_counter()-start)*1000/L)
        print(label,'ms',median(times),'KV',cache.buf.nbytes,'depth',sum(r[1] for r in rows)/64,flush=True)
verify()
