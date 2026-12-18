from stream16 import *
@t.inference_mode()
def verify():
    m=reload14('full',0)
    chars,p,g,y=prepare(m,book()[:8193])
    for kb in (4,16,64):
        mem=memory(0,kb)
        initial=mem.table.copy()
        q=mix(p,suggestions(initial,chars,g,True,True),mem.strength).cpu().numpy()
        results=[]
        for i,prob in enumerate(p.cpu().numpy()):
            results.append(mem.predict(chars[i],prob))
            mem.observe(chars[i+1])
        np.testing.assert_array_equal(mem.table,initial)
        np.testing.assert_allclose(results,q,atol=1e-7,rtol=1e-6)
        print(kb,'KiB, predictions and final state checked',len(q))
    stream=Stream(m)
    mem=memory(0,64)
    results=[]
    for i in range(256):
        if i%64==0:stream.used=0
        z,_=stream.push(t.tensor([[int(chars[i])]],device='cuda'),4)
        results.append(mem.predict(chars[i],z.softmax(0).cpu().numpy()))
        mem.observe(chars[i+1])
    np.testing.assert_allclose(results,q[:256],atol=1e-5,rtol=1e-4)
    print('GPU incremental vs batch max',np.abs(results-q[:256]).max())
    alt=t.tensor(chars[:257].copy())
    alt[114:]=(alt[114:]+17)%64
    cc,pp,gg,_=prepare(m,alt)
    info=suggestions(memory(0,64).table,cc,gg,True,True)
    qq=mix(pp,info,1.).cpu().numpy()
    np.testing.assert_allclose(qq[:114],q[:114],atol=1e-5)
    print('future perturbation test passed')
verify()
