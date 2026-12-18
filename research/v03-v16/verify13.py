from stream13 import *
import statistics
@t.inference_mode()
def verify():
    m=restore(10,0)
    dense=read('dense',0)
    th=float((folder/'th0.txt').read_text())
    ids=jane()[:L].cuda()[None]
    x,k,v=m.start(ids)
    anchor=x
    done=t.zeros_like(ids,dtype=t.bool)
    early=t.zeros_like(x)
    for i in range(1,11):
        d,g=m.update(x,k,v)
        z=x+g.sigmoid()*(anchor+d-x)
        y,c=fused(x,anchor,d,g)
        t.testing.assert_close(y,z,atol=1e-5,rtol=1e-5)
        t.testing.assert_close(c,(z-x).square().sum(-1)/x.square().sum(-1),atol=1e-5,rtol=1e-5)
        stop=((c<=th**2)&(i>=2))|(i==10)
        early=t.where((stop&~done).unsqueeze(-1),y,early)
        done|=stop
        x=y
    changed=ids.clone()
    changed[:,32:]=(changed[:,32:]+13)%64
    t.testing.assert_close(m(changed)[:,:32],m(ids)[:,:32],atol=2e-5,rtol=1e-5)
    print('gate, threshold and causality checks passed',flush=True)
    for kind,net,dep,threshold in [('dense',dense,3,None),('loop3',m,3,None),('loop10',m,10,None),('adaptive',m,10,th),('loop100',m,100,None)]:
        cache=DenseCache(net) if kind=='dense' else Cache(net)
        net.depth=dep
        ref=net(ids)[0] if threshold is None else m.logits(early)[0]
        def run():
            cache.used=0
            return [cache.push(x,dep,threshold) for x in ids.split(1,1)]
        rows=run()
        pred=t.stack([p for p,_ in rows])
        err=float((pred-ref).abs().max())
        t.testing.assert_close(pred,ref,atol=.0002,rtol=.0001)
        if kind!='dense':
            cache.used=0
            t.testing.assert_close(cache.push(ids,dep,threshold)[0],ref[-1],atol=.0002,rtol=.0001)
        t.cuda.synchronize()
        durations=[]
        for _ in range(3):
            tic=time.perf_counter()
            run()
            t.cuda.synchronize()
            durations.append(time.perf_counter()-tic)
        print(kind,'cache bytes',cache.buf.numel()*4,'max error',err,'steps',sum(n for _,n in rows)/L,'ms/char',1000*statistics.median(durations)/L,flush=True)
verify()
