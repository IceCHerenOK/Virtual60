from twin14 import *
from eval13 import sweep
def change(p,q):
    return .5*(p.softmax(-1)-q.softmax(-1)).abs().sum(-1)
@t.inference_mode()
def evaluate14(m,data,thresholds,depth):
    windows=data.unfold(0,L+1,L)
    n=len(windows)*L
    totals={key:t.zeros(5,device='cuda',dtype=t.float64) for key in list(range(2,depth+1,2))+thresholds}
    def add(key,p,steps):
        ok=p.argmax(-1)==y
        u=totals[key]
        u[0]+=F.cross_entropy(p.flatten(0,1),y.flatten(),reduction='sum')
        u[1]+=ok.sum()
        u[2]+=steps.sum() if isinstance(steps,t.Tensor) else steps*y.numel()
        u[3]+=(ok&~first).sum()
        u[4]+=(~ok&first).sum()
    for v in windows.split(256):
        y=v[:,1:]
        pr=list(m.passes(v[:,:-1],depth))
        first=pr[0].argmax(-1)==y
        for i,p in enumerate(pr):add(2*i+2,p,2*i+2)
        d1,d2=change(pr[0],pr[1]),change(pr[1],pr[2])
        for th in thresholds:
            stop=d1<=th
            mid=d2<=th
            result=t.where(stop[...,None],pr[1],t.where(mid[...,None],pr[2],pr[3]))
            add(th,result,t.where(stop,4,t.where(mid,6,8)))
    return {k:(float(v[0]/n/math.log(2)),float(v[1]/n),float(v[2]/n),int(v[3]),int(v[4])) for k,v in totals.items()}
if __name__=='__main__':
    dev=a[900000:1000000].cuda()
    tests={'shakespeare':a[1000000:].cuda(),'middlemarch':novel().cuda()}
    print([(k,(len(d)-1)//L*L) for k,d in tests.items()])
    with (dest/'scores.csv').open('w',newline='') as f:
        out=csv.writer(f)
        out.writerow(['seed','corpus','model','passes','bpc','acc','depth','fixed','broken'])
        for seed in range(3):
            for kind in ('full','plain'):
                m=reload14(kind,seed)
                grid=[.0,.01,.02,.03,.04,.05,.06,.08,.1,.15,.2,.3,.5,1.]
                v=evaluate14(m,dev,grid,8)
                th=min([k for k in grid if v[k][0]<=v[8][0]+.01],key=lambda k:v[k][2])
                print(kind,seed,'threshold',th,v[8],v[th],flush=True)
                (dest/f'{kind}{seed}.txt').write_text(str(th))
                for name,data in tests.items():
                    rows=evaluate14(m,data,[th],16)
                    for key,r in rows.items():
                        assert abs((r[1]-rows[2][1])*((len(data)-1)//L*L)-(r[3]-r[4]))<.01
                        out.writerow([seed,name,kind,'auto' if key==th else key,*r])
                    print(kind,seed,name,rows[2],rows[8],rows[th],flush=True)
                    f.flush()
            for name,data in tests.items():
                out.writerow([seed,name,'dense12',3,*score(read('dense',seed),data),3,'',''])
                th=float(Path(f'v13/th{seed}.txt').read_text())
                r=sweep(restore(10,seed),data,[10],[th])
                out.writerow([seed,name,'loop13','auto',*r[th],'',''])
                f.flush()
