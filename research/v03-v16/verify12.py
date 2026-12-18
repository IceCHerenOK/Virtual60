from transformer12 import *
@t.inference_mode()
def lazy(m,ids):
    # For single-context generation, skip synthesis for unused experts.
    x=m.emb(ids)+m.pos[:ids.shape[1]]
    count=0
    for j,layer in enumerate(m.blocks):
        x=layer(x)
        h=layer.pre(x).flatten(0,1)
        gates=select(h)
        y=t.zeros_like(h)
        for i in range(3):
            idx=t.nonzero(gates[:,i],as_tuple=True)[0]
            if not len(idx):continue
            u,v=.2*t.tanh((m.shared[:,i*64:(i+1)*64]@m.maps[j])*5)
            count+=1
            y.index_add_(0,idx,(F.gelu(h[idx]@u.T)@v)*gates[idx,i,None])
        x=x+y.view_as(x)
    return m.head(m.norm(x)),count
def checks():
    m=read('route',0)
    x=a[1000000:1002048].view(32,64).cuda()
    dense=m(x,True)
    base=m(x)
    t.testing.assert_close(dense,base,rtol=1e-4,atol=2e-5)
    params=list(m.parameters())
    a1=t.autograd.grad(base.square().mean(),params)
    a2=t.autograd.grad(dense.square().mean(),params)
    for u,v in zip(a1,a2):t.testing.assert_close(u,v,rtol=1e-3,atol=2e-5)
    print('gradient max',max(float((u-v).abs().max()) for u,v in zip(a1,a2)))
    with t.inference_mode():
        z=external()[:B*L].view(B,L).cuda()
        changed=z.clone()
        changed[:,32:]=(z[:,32:]+17)%64
        trace=[]
        y=m(z,trace=trace)
        diff=(y[:,:32]-m(changed)[:,:32]).abs().max()
        assert diff<1e-5
        print('causality max',float(diff),'active counts',t.stack(trace).tolist())
        assert all(int(r.sum())==B*L*2 for r in trace)
        for size in (1,9,64):
            sample=z[:1,:size]
            out1,c=lazy(m,sample)
            t.testing.assert_close(out1,m(sample),atol=3e-5,rtol=1e-4)
            if size==1:assert c==6
            print('context',size,'blocks generated',c)
def timing():
    z=external()[:B*L].view(B,L).cuda()
    with t.inference_mode():
        for k in kinds:
            m=read(k,0)
            for ref in ([False,True] if k=='route' else [False]):
                for _ in range(10):m(z,ref)
                t.cuda.synchronize()
                start=time.perf_counter()
                for _ in range(100):m(z,ref)
                t.cuda.synchronize()
                print(k,ref,'batch ms',10*(time.perf_counter()-start))
if __name__=='__main__':
    checks()
    timing()

