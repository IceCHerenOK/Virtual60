from model22 import *
import json,random,time,argparse
SEEDS=range(5)
RATES=(.0015,.005,.015)
EPOCHS=5
def fit(kind,seed,data,dev,folder,rates=RATES,epochs=EPOCHS,*,factory=Net,restore=load):
    f=folder/f'{kind}_{seed}.json'
    if f.exists():
        r=json.loads(f.read_bytes())
        assert r['sha']==hashlib.sha256(f.with_suffix('.bin').read_bytes()).hexdigest() and r['epochs']==epochs and tuple(r['rates'])==tuple(rates)
        return
    x,y=data
    best=float('inf')
    hist=[]
    peak=0
    total=0.
    for rate in rates:
        t.manual_seed(seed)
        m=factory(kind).cuda()
        opt=t.optim.Adam(m.parameters(),lr=rate,fused=True)
        rng=t.Generator(device='cuda').manual_seed(seed)
        elapsed=0.
        for epoch in range(1,epochs+1):
            t.cuda.synchronize()
            t.cuda.reset_peak_memory_stats()
            start=time.perf_counter()
            for ids in t.randperm(len(x),generator=rng,device='cuda').split(4096):
                opt.zero_grad(set_to_none=True)
                loss=F.cross_entropy(m(x[ids]),y[ids])
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(),1.)
                opt.step()
            t.cuda.synchronize()
            dt=time.perf_counter()-start
            total+=dt;elapsed+=dt
            peak=max(peak,t.cuda.max_memory_allocated())
            m.eval()
            bpc,acc=score(m,dev)
            m.train()
            hist.append(dict(rate=rate,epoch=epoch,elapsed=elapsed,bpc=bpc,acc=acc))
            if bpc<best:
                best=bpc
                chosen=hist[-1]
                raw=serialize(m)
        del m,opt
    check=score(restore(kind,raw,'cuda'),dev)[0]
    assert abs(best-check)<1.e-5
    f.with_suffix('.bin').write_bytes(raw)
    record=dict(kind=kind,seed=seed,rates=rates,epochs=epochs,best=chosen,history=hist,sha=hashlib.sha256(raw).hexdigest(),
                bytes=len(raw),total_s=total,training_peak=peak,torch=t.__version__,device=t.cuda.get_device_name())
    f.write_text(json.dumps(record,indent=2,allow_nan=False))
    print(kind,seed,round(best,5),chosen['rate'],chosen['epoch'],round(total,3),flush=True)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--tag',default='main')
    parser.add_argument('--seeds',nargs='+',type=int,default=list(SEEDS))
    parser.add_argument('--models',nargs='+',choices=NAMES,default=NAMES)
    parser.add_argument('--epochs',type=int,default=EPOCHS)
    parser.add_argument('--rates',nargs='+',type=float,default=RATES)
    args=parser.parse_args()
    if not args.tag.isidentifier():raise ValueError('bad tag')
    folder=OUT/args.tag
    folder.mkdir(exist_ok=True)
    t.set_num_threads(3)
    train,dev=map(device_data,make_train())
    print(t.__version__,t.cuda.get_device_name(),len(train[0]),len(dev[0]),args,flush=True)
    for seed in args.seeds:
        order=list(args.models)
        random.Random(seed+22).shuffle(order)
        for k in order:fit(k,seed,train,dev,folder,args.rates,args.epochs)
if __name__=='__main__':main()
