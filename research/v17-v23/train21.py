"""Training only. Held-out corpora are deliberately absent from this script."""
from model21 import *
import argparse,time,json,random
BATCH=32
def cases(key):
    # A tag ':fixed' disables address learning for a paired ablation.
    name,_,mode=key.partition(':')
    if mode not in ('','fixed'):raise ValueError(key)
    return Spec.parse(name),mode!='fixed'
def pathof(folder,key,seed):
    return folder/(key.replace(':','_')+'_'+str(seed))
def fit(key,seed,data,dev,indices,folder,lr,code_lr,steps,interval,freeze):
    s,learn=cases(key)
    prefix=pathof(folder,key,seed)
    summary=prefix.with_suffix('.json')
    config=dict(key=key,seed=seed,lr=lr,code_lr=code_lr,steps=steps,interval=interval,batch=BATCH,freeze=freeze)
    if summary.exists():
        rec=json.loads(summary.read_bytes())
        assert rec['config']==config and hashlib.sha256(prefix.with_suffix('.bin').read_bytes()).hexdigest()==rec['sha']
        return
    t.manual_seed(seed)
    m=Model(s,learn_codes=learn).cuda()
    if s.grouped:
        initial=m.bank.byte_codes().detach().clone()
        groups=[{'params':[*m.core.parameters(),m.bank.book]}]
        if learn:groups.append({'params':[m.bank.z],'lr':code_lr,'weight_decay':0.})
    else:groups=[{'params':list(m.parameters())}]
    opt=t.optim.AdamW(groups,lr=lr,fused=True)
    t.cuda.synchronize()
    start=time.perf_counter()
    peak=0
    best=float('inf')
    chosen=0
    elapsed=0.
    history=[]
    params=[p for p in m.parameters() if p.requires_grad]
    t.cuda.reset_peak_memory_stats()
    for step in range(1,steps+1):
        if freeze and step==freeze+1 and s.grouped:
            m.bank.z.requires_grad_(False)
        ids=data[indices[step-1]]
        opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(m(ids[:,:-1]).flatten(0,1),ids[:,1:].flatten())
        loss.backward()
        nn.utils.clip_grad_norm_(params,1.)
        opt.step()
        if step%interval==0 or step==steps:
            t.cuda.synchronize()
            elapsed+=time.perf_counter()-start
            peak=max(peak,t.cuda.max_memory_allocated())
            raw=pack(m)
            valid,acc=score(explicit(raw,'cuda'),dev)
            changed=float((m.bank.byte_codes()!=initial).float().mean()) if s.grouped else 0.
            history.append(dict(step=step,val_bpc=valid,val_acc=acc,last_ce=float(loss.detach()),changed=changed))
            if not math.isfinite(valid):raise ValueError('invalid validation')
            if valid<best:
                best=valid
                chosen=step
                best_bytes=raw
            t.cuda.synchronize()
            t.cuda.reset_peak_memory_stats()
            start=time.perf_counter()
    assert chosen>0
    prefix.with_suffix('.bin').write_bytes(best_bytes)
    result=dict(config=config,sha=hashlib.sha256(best_bytes).hexdigest(),best=best,chosen=chosen,history=history,
                weight_bytes=len(best_bytes),bank_bytes=s.bank_bytes,logical=6*64*s.h,training_parameters=sum(x.numel() for x in params),
                train_seconds=elapsed,peak_training=peak,torch=t.__version__,gpu=t.cuda.get_device_name(),num_codes=s.num_codes)
    if s.grouped:
        codes=unpack(best_bytes)[3]
        ids=addresses(t.from_numpy(codes),s).numpy().reshape(-1)
        result.update(unique=len(set(ids)),changed=float((codes!=initial.cpu().numpy()).mean()))
    summary.write_text(json.dumps(result,indent=2,allow_nan=False))
    print(seed,key,'val',round(best,5),'at',chosen,'s',round(elapsed,2),'changed',round(result.get('changed',0.),3),flush=True)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('models',nargs='+')
    parser.add_argument('--tag',required=True)
    parser.add_argument('--seeds',type=int,nargs='+',default=[0,1,2,3,4])
    parser.add_argument('--lr',type=float,default=.003)
    parser.add_argument('--code-lr',type=float,default=.002)
    parser.add_argument('--steps',type=int,default=800)
    parser.add_argument('--interval',type=int,default=200)
    parser.add_argument('--freeze',type=int,default=0)
    args=parser.parse_args()
    assert '/' not in args.tag and '\\' not in args.tag and args.tag not in ('.','..')
    folder=ROOT21/args.tag
    folder.mkdir(exist_ok=True)
    t.set_num_threads(3)
    print(t.__version__,t.cuda.get_device_name(),args,flush=True)
    data,dev=[x.cuda() for x in training()]
    for seed in args.seeds:
        rng=t.Generator().manual_seed(seed)
        idx=(t.randint(0,len(data)-CONTEXT,(args.steps,BATCH,1),generator=rng)+t.arange(CONTEXT+1)).cuda()
        order=args.models[:]
        random.Random(211+seed).shuffle(order)
        for key in order:
            fit(key,seed,data,dev,idx,folder,args.lr,args.code_lr,args.steps,args.interval,args.freeze)
if __name__=='__main__':main()
