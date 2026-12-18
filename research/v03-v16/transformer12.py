from common8 import *
from train import a,alphabet
import numpy as np,hashlib,re,csv
nn=t.nn
out=Path('v12')
L=64
N=600
B=32
kinds=['dense','gen','route','wide']
def external():
    raw=Path('dorian.txt').read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='38f36b510417177aa87a6a24c968e3ec63a447b7df36a9c1a7c5a3f2d9e51547'
    text=raw.decode('utf8').split('*** START OF')[1].split('***',1)[1].split('*** END OF')[0]
    text=re.sub(r'\s+',' ',text.translate({8216:39,8217:39,8220:34,8221:34,8212:45}))
    return t.tensor([alphabet.index(c) for c in text if c in alphabet])
class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm=nn.LayerNorm(64)
        self.pre=nn.LayerNorm(64)
        self.qkv=nn.Linear(64,192,bias=False)
        self.proj=nn.Linear(64,64,bias=False)
    def forward(self,x):
        b,l,_=x.shape
        q,k,v=self.qkv(self.norm(x)).view(b,l,3,4,16).permute(2,0,3,1,4).unbind()
        att=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        return x+self.proj(att.transpose(1,2).reshape(b,l,64))
def select(x):
    logits=x[:,:60].reshape(-1,3,20).mean(-1)
    val,ids=logits.topk(2,dim=1)
    return t.zeros_like(logits).scatter(1,ids,2*val.softmax(1))
def ff(x,w,route,reference=False):
    if not route:return F.gelu(x@w[0].T)@w[1]
    gates=select(x)
    y=t.zeros_like(x)
    for i,(u,v) in enumerate(w.view(2,3,64,64).unbind(1)):
        if reference:
            y=y+(F.gelu(x@u.T)@v)*gates[:,i,None]
        else:
            idx=t.nonzero(gates[:,i],as_tuple=True)[0]
            z=F.gelu(x.index_select(0,idx)@u.T)@v
            y.index_add_(0,idx,z*gates[idx,i,None])
    return y
class Tiny(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.emb=nn.Embedding(64,64)
        self.pos=nn.Parameter(t.randn(L,64)*.08)
        self.blocks=nn.ModuleList(Block() for _ in range(3))
        self.norm=nn.LayerNorm(64)
        self.head=nn.Linear(64,64,bias=False)
        if kind in ('gen','route'):
            self.shared=nn.Parameter(t.randn(2,192,64)*.07)
            self.maps=nn.Parameter(t.randn(3,2,64,64)/8)
        else:
            self.tables=nn.Parameter(t.randn(3,2,128 if kind=='dense' else 192,64)*.07)
    def weights(self):
        if hasattr(self,'shared'):return .2*t.tanh((self.shared@self.maps)*5)
        return self.tables
    def forward(self,ids,reference=False,trace=None):
        x=self.emb(ids)+self.pos[:ids.shape[1]]
        for layer,w in zip(self.blocks,self.weights().unbind()):
            x=layer(x)
            h=layer.pre(x).flatten(0,1)
            if trace is not None:trace.append((select(h)>0).sum(0))
            x=x+ff(h,w,self.kind=='route',reference).view_as(x)
        return self.head(self.norm(x))
def read(kind,seed,device='cuda'):
    m=Tiny(kind).to(device)
    vec=t.from_numpy(np.fromfile(out/f'{kind}{seed}.bin',dtype='<f4')).to(device)
    assert vec.numel()==sum(p.numel() for p in m.parameters())
    nn.utils.vector_to_parameters(vec,m.parameters())
    return m.eval()
@t.no_grad()
def score(m,data):
    n=(len(data)-1)//L*L
    total=t.zeros(2,device=data.device)
    for v in data[:n+1].unfold(0,L+1,L).split(128):
        p=m(v[:,:-1]).flatten(0,1)
        y=v[:,1:].flatten()
        total[0]+=F.cross_entropy(p,y,reduction='sum')
        total[1]+=(p.argmax(1)==y).sum()
    return float(total[0]/n/math.log(2)),float(total[1]/n)
def batches(seed):
    rng=t.Generator().manual_seed(seed)
    return (t.randint(0,900000-L,(N,B,1),generator=rng)+t.arange(L+1)).cuda()
def fit(kind,seed,data,dev,indices,steps=N):
    t.manual_seed(seed)
    m=Tiny(kind).cuda()
    opt=t.optim.AdamW(m.parameters(),lr=.003,fused=True)
    t.cuda.reset_peak_memory_stats()
    best=100
    elapsed=0
    start=time.perf_counter()
    for step in range(1,steps+1):
        v=data[indices[step-1]]
        loss=F.cross_entropy(m(v[:,:-1]).flatten(0,1),v[:,1:].flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(),1.)
        opt.step()
        if step%100==0 or step==steps:
            t.cuda.synchronize()
            elapsed+=time.perf_counter()-start
            peak=t.cuda.max_memory_allocated()
            metric=score(m,dev)[0]
            if metric<best:
                best=metric
                chosen=step
                nn.utils.parameters_to_vector(m.parameters()).detach().cpu().numpy().tofile(out/f'{kind}{seed}.bin')
            if step==300:print('half',kind,seed,round(elapsed,2),flush=True)
            t.cuda.synchronize()
            t.cuda.reset_peak_memory_stats()
            start=time.perf_counter()
    return chosen,best,elapsed,peak
if __name__=='__main__':
    print(t.__version__,t.cuda.get_device_name(),flush=True)
    data,dev,test,novel=[v.cuda() for v in (a[:900000],a[900000:1000000],a[1000000:],external())]
    print('targets',*[(len(v)-1)//L*L for v in (dev,test,novel)],flush=True)
    with (out/'scores.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['kind','seed','bytes','checkpoint','val_bpc','seconds','train_peak','test_bpc','test_acc','novel_bpc','novel_acc'])
        for seed in range(3):
            idx=batches(seed)
            for kind in kinds[seed:]+kinds[:seed]:
                metrics=fit(kind,seed,data,dev,idx)
                m=read(kind,seed)
                assert abs(score(m,dev)[0]-metrics[1])<.0001
                row=[kind,seed,(out/f'{kind}{seed}.bin').stat().st_size,*metrics,*score(m,test),*score(m,novel)]
                print(*row,flush=True)
                writer.writerow(row)
                f.flush()
                del m
