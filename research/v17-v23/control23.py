"""V23.2. Matched-parameter residual MLP and a separate time-matched trial."""
from model23 import *
import time,sys,random
from stats21 import compare
CTRL=OUT/'control'
KINDS=('kron','diag','residual')
FRESH={
    'oz':(55,'969BFFAB7740D4D8A0BAC332D78BD0152AD4A40A2EFC52F06C74A9BB6120BE75'),
    'screw':(209,'171AFA184A54B6004194E02047F5D01CF216D8BC519DDFB671A1E41D80BBDF65'),
    'garden':(113,'40709A2894F0816A97DD8A67D3082CFC4DAC31E45B45EE55A908D62E1DD18C23')}

class Residual(Net):
    def __init__(self):
        super().__init__('linear')
        self.A=nn.Linear(80,16,bias=False)
        self.B=nn.Linear(16,80,bias=False)
    def features(self,h):
        return h+self.B(F.gelu(self.A(h)))

def build(k,seed):
    t.manual_seed(seed)
    m=Residual() if k=='residual' else Net(k)
    assert sum(v.numel() for v in m.parameters())==40736
    return m.cuda()

def snapshot(k,seed,regime,model,elapsed,steps,samples):
    buf=serialize(model)
    path=CTRL/f'{regime}_{k}_{seed}.bin'
    assert len(buf)==162944
    path.write_bytes(buf)
    row=dict(kind=k,seed=seed,regime=regime,seconds=elapsed,steps=steps,samples=samples,
             sha=hashlib.sha256(buf).hexdigest(),rate=.005)
    path.with_suffix('.json').write_text(json.dumps(row,indent=2))
    print(regime,k,seed,round(elapsed,4),steps,samples,flush=True)

def step(model,opt,x,y):
    opt.zero_grad(set_to_none=True)
    loss=F.cross_entropy(model(x),y)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(),1.)
    opt.step()

def train():
    x,y=device_data(make_train()[0])
    for k in KINDS:
        m=build(k,97)
        opt=t.optim.Adam(m.parameters(),lr=.005,fused=True)
        for _ in range(12):step(m,opt,x[:4096],y[:4096])
        del m,opt
    t.cuda.synchronize()
    for seed in range(5):
        order=list(KINDS)
        random.Random(232+seed).shuffle(order)
        for k in order:
            if (CTRL/f'time_{k}_{seed}.json').exists() and (k!='residual' or (CTRL/f'epochs_{k}_{seed}.json').exists()):continue
            m=build(k,seed)
            opt=t.optim.Adam(m.parameters(),lr=.005,fused=True)
            rng=t.Generator(device='cuda').manual_seed(seed)
            steps=samples=epochs=0
            timed=False
            elapsed=0.
            t.cuda.synchronize()
            start=time.perf_counter()
            while not timed or (k=='residual' and epochs<5):
                updates=t.randperm(len(x),generator=rng,device='cuda').split(4096)
                for i,ids in enumerate(updates):
                    step(m,opt,x[ids],y[ids])
                    steps+=1
                    samples+=len(ids)
                    if (i+1)%4!=0 and (i+1)!=len(updates):continue
                    t.cuda.synchronize()
                    elapsed+=time.perf_counter()-start
                    if not timed and elapsed>=12.:
                        snapshot(k,seed,'time',m,elapsed,steps,samples)
                        timed=True
                    if k=='residual' and epochs==4 and i+1==len(updates):
                        snapshot(k,seed,'epochs',m,elapsed,steps,samples)
                    start=time.perf_counter()
                    if timed and (k!='residual' or epochs>=5):break
                epochs+=1
            del m,opt

def restore(regime,k,seed):
    if regime=='epochs' and k!='residual':
        buf,meta=checkpoint(k,seed)
        a=meta['best']
        assert a['rate']==.005 and a['epoch']==5
        meta=dict(seconds=a['elapsed'],steps=1100,samples=899991*5,sha=meta['sha'])
    else:
        path=CTRL/f'{regime}_{k}_{seed}.bin'
        buf=path.read_bytes()
        meta=json.loads(path.with_suffix('.json').read_bytes())
        assert meta['sha']==hashlib.sha256(buf).hexdigest()
        assert meta['seed']==seed and meta['kind']==k and meta['regime']==regime
        if regime=='epochs':assert meta['steps']==1100 and meta['samples']==899991*5
        else:assert 12.<=meta['seconds']<12.5
    m=build(k,seed)
    w=t.from_numpy(np.frombuffer(buf,'<f4').copy()).cuda()
    assert len(w)==40736 and t.isfinite(w).all()
    nn.utils.vector_to_parameters(w,m.parameters())
    m.gru.flatten_parameters()
    assert serialize(m)==buf
    return m.eval(),meta

def books():
    for name,(num,sha) in FRESH.items():
        raw=(CTRL/'data'/f'pg{num}.txt').read_bytes()
        assert hashlib.sha256(raw).hexdigest()==sha.lower()
        body=raw.decode('utf-8-sig').split('*** START OF',1)[1].split('***',1)[1].split('*** END OF',1)[0]
        text=encode(re.sub(r'\s+',' ',body.translate({8216:39,8217:39,8220:34,8221:34,8212:45})))
        yield name,device_data(windows(text))

@t.inference_mode()
def evaluate():
    # Confirm all training outputs before loading the new books.
    for k in KINDS:
        for seed in range(5):
            for mode in ('epochs','time'): restore(mode,k,seed)
    data=dict(books())
    out=dict(books={name:len(y) for name,(_,y) in data.items()})
    for mode in ('epochs','time'):
        metrics={}
        for k in KINDS:
            rows=[]
            for seed in range(5):
                m,meta=restore(mode,k,seed)
                if k!='residual':m.native=True
                values=np.asarray([score(m,v) for v in data.values()])
                values[:,1]*=100
                rows.append(dict(seed=seed,meta=meta,books=values.tolist(),mean=values.mean(0).tolist()))
            avg=np.array([r['mean'] for r in rows]).mean(0)
            print(mode,k,avg,flush=True)
            metrics[k]=dict(bpc=float(avg[0]),acc=float(avg[1]),runs=rows)
        pairs={}
        for k in KINDS[:2]:
            a,b=(np.asarray([r['mean'] for r in metrics[name]['runs']]) for name in (k,'residual'))
            pairs[k]=dict(bpc=compare(b[:,0],a[:,0]),acc=compare(a[:,1],b[:,1]))
            print(mode,k,pairs[k]['bpc']['mean'],pairs[k]['bpc']['paired_t95'],flush=True)
        out[mode]=dict(metrics=metrics,versus_residual=pairs)
    (CTRL/'summary.json').write_text(json.dumps(out,indent=2,allow_nan=False))

if __name__=='__main__':
    t.set_num_threads(3)
    if sys.argv[1:]==['--eval']:evaluate()
    else:train()
