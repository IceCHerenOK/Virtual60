from critic15 import *
@t.inference_mode()
def evaluate(seed,name,data,writer):
    model,net,th=load15(seed)
    dense=read('dense',seed)
    data=data.cuda()
    windows=data.unfold(0,L+1,L)
    n=len(windows)*L
    total={}
    depths=t.zeros(4,device='cuda',dtype=t.long)
    changes=t.zeros(3,device="cuda",dtype=t.long)
    for v in windows.split(256):
        y=v[:,1:].flatten()
        ps=t.stack(list(model.passes(v[:,:-1])),2).flatten(0,1)
        obs=observe(net,ps.unbind(1))
        last,take=decide(obs,th)
        idx=t.arange(len(y),device='cuda')
        depths+=F.one_hot(last,4).sum(0)
        previous=ps[idx,last].argmax(1)
        selected=ps[idx,take].argmax(1)
        changes+=t.stack([(previous!=selected).sum(),((previous!=y)&(selected==y)).sum(),((previous==y)&(selected!=y)).sum()])
        fixed=ps[:,1].argmax(1)==y
        def add(key,p,steps,back,conf=None):
            win=p.argmax(1)==y
            nll=F.cross_entropy(p,y,reduction='sum')
            if conf is None:conf=p.softmax(1).amax(1)
            r=t.stack([win.sum(),nll,steps.sum(),back.sum(),(win&~fixed).sum(),(~win&fixed).sum(),((conf-win.float())**2).sum()]).double()
            total[key]=total.get(key,0)+r
        zero=t.zeros_like(y)
        for j in range(4):add('fixed'+str(2*j+2),ps[:,j],zero+2*j+2,zero)
        add('stop',ps[idx,last],2*last+2,zero)
        add('critic',ps[idx,take],2*last+2,last-take,obs[idx,take,0].sigmoid())
        add('confidence',ps[idx,take],2*last+2,last-take)
        add('dense',dense(v[:,:-1]).flatten(0,1),zero+3,zero)
    for key,r in total.items():
        right,loss,steps,back,fix,breaks,brier=r.tolist()
        assert right-total['fixed4'][0].item()==fix-breaks
        writer.writerow([seed,name,n,key,right/n,loss/n/math.log(2),steps/n,back/n,int(fix),int(breaks),brier/n])
    print(seed,name,n,depths.tolist(),changes.tolist(),*[round(float(total[k][0])/n,6) for k in ('fixed4','stop','critic','dense')],flush=True)
if __name__=='__main__':
    tests={'study':study(),'shakespeare':a[1000000:],'middlemarch':novel()}
    with (root15/'scores.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['seed','corpus','tokens','mode','acc','bpc','depth','rollback','fixed','broken','brier'])
        for seed in range(3):
            for name,data in tests.items():
                evaluate(seed,name,data,writer)
                f.flush()
