from loop13 import *
import ctypes as ct
lib=ct.CDLL(str(base/'v13/gated13.dll'))
lib.gated13.argtypes=[ct.c_void_p]*6+[ct.c_int,ct.c_void_p]
def fused(x,anchor,d,g):
    y=t.empty_like(x)
    change=x.new_empty(x.shape[:-1])
    arrays=(x,anchor,d,g,y,change)
    assert all(v.is_cuda and v.dtype==t.float32 and v.is_contiguous() for v in arrays)
    assert x.shape==anchor.shape==d.shape==g.shape and x.size(-1)==64
    err=lib.gated13(*[v.data_ptr() for v in arrays],change.numel(),t.cuda.current_stream().cuda_stream)
    if err:raise RuntimeError(err)
    return y,change
@t.inference_mode()
def sweep(m,data,depths,thresholds):
    sums={k:t.zeros(3,device='cuda') for k in depths+thresholds}
    windows=data.unfold(0,L+1,L)
    n=len(windows)*L
    def add(key,p,steps):
        p=p.flatten(0,1)
        sums[key][0]+=F.cross_entropy(p,y,reduction='sum')
        sums[key][1]+=(p.argmax(1)==y).sum()
        sums[key][2]+=steps
    for v in windows.split(256):
        y=v[:,1:].flatten()
        anchor,k,val=m.start(v[:,:-1])
        x=anchor
        states=[]
        diffs=[]
        for j in range(1,max(depths)+1):
            d,g=m.update(x,k,val)
            x,change=fused(x,anchor,d,g)
            if j in depths:add(j,m.logits(x),j*y.numel())
            if 2<=j<=10:
                states.append(x)
                diffs.append(change)
            if j==10:
                z=t.stack(states,2)
                diff=t.stack(diffs,2)
                for th in thresholds:
                    mask=diff<=th**2
                    mask[:,:,-1]=True
                    idx=mask.int().argmax(2)
                    final=z.gather(2,idx[:,:,None,None].expand(-1,-1,1,64)).squeeze(2)
                    add(th,m.logits(final),(idx+2).sum())
    return {key:(float(u[0]/n/math.log(2)),float(u[1]/n),float(u[2]/n)) for key,u in sums.items()}
if __name__=='__main__':
    dev=a[900000:1000000].cuda()
    tests={'shakespeare':a[1000000:].cuda(),'jane':jane().cuda()}
    print('samples',[(k,(len(d)-1)//64*64) for k,d in tests.items()])
    with (folder/'scores.csv').open('w',newline='') as f:
        out=csv.writer(f)
        out.writerow(['seed','corpus','model','bpc','acc','depth'])
        for seed in range(3):
            m=restore(10,seed)
            grid=[.001,.005,.01,.02,.04,.06,.08,.10,.15,.2,.3,.5]
            v=sweep(m,dev,[10],grid)
            th=min([k for k in grid if v[k][0]<=v[10][0]+.01] or [.00001],key=lambda k:v.get(k,v[10])[2])
            print(seed,'threshold',th,v[10],v.get(th))
            Path(f'v13/th{seed}.txt').write_text(str(th))
            for name,data in tests.items():
                rows=sweep(m,data,[1,2,3,5,10,20,50,100],[th])
                for k,metrics in rows.items():out.writerow([seed,name,'adaptive' if k==th else str(k),*metrics])
                for kind,other,depth in [('single',restore(1,seed),1),('dense',read('dense',seed),3)]:
                    out.writerow([seed,name,kind,*score(other,data),depth])
                print(seed,name,rows[10],rows[100],rows[th],flush=True)
                f.flush()
