from loop13 import *
dest=Path('v14')
def novel():
    raw=Path('middlemarch.txt').read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='dc2e0107e6ae07e8e33da934b2ec4e8e600826a2e0cd48df265119cd02e5fb50'
    text=raw.decode('utf8').split('*** START OF')[1].split('***',1)[1].split('*** END OF')[0]
    text=re.sub(r'\s+',' ',text.translate({8216:39,8217:39,8220:34,8221:34,8212:45}))
    return t.tensor([alphabet.index(c) for c in text if c in alphabet])
class Cell(nn.Module):
    def __init__(self,dynamic):
        super().__init__()
        self.kv=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,128,bias=False))
        self.q=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,64,bias=False))
        self.proj=nn.Linear(64,64,bias=False)
        self.pre=nn.LayerNorm(64)
        self.ff=nn.Sequential(nn.Linear(64,128,bias=False),nn.GELU(),nn.Linear(128,64,bias=False))
        if dynamic:
            self.write=nn.Linear(80,40)
            self.low=nn.Linear(64,8,bias=False)
            self.up=nn.Linear(24,64,bias=False)
    def cache(self,x):
        return self.kv(x).view(*x.shape[:2],2,4,16).permute(2,0,3,1,4).unbind()
    def forward(self,x,mem,kv,first,causal=True):
        q=self.q(x).view(*x.shape[:2],4,16).transpose(1,2)
        ctx=self.proj(F.scaled_dot_product_attention(q,*kv,is_causal=causal).transpose(1,2).reshape_as(x))
        h=self.pre(x+ctx)
        y=ctx+self.ff(h)
        if hasattr(self,'write'):
            v,g,coef=self.write(t.cat((h,mem),-1)).split([16,16,8],-1)
            mem=mem+g.sigmoid()*(v.tanh()-mem)
            y=y+self.up(t.cat([mem,self.low(h)*coef.tanh()],-1))
        return x+y*(1. if first else .25),mem
class Twin(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.emb=nn.Embedding(64,64)
        self.pos=nn.Parameter(t.randn(L,64)*.08)
        self.head=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,64,bias=False))
        self.cells=nn.ModuleList(Cell(kind=='full') for _ in range(2))
    def passes(self,ids,depth=8):
        x=self.emb(ids)+self.pos[:ids.shape[1]]
        mem=x.new_zeros((*ids.shape,16))
        caches=[]
        for i in range(depth):
            cell=self.cells[i%2]
            if i<2:caches.append(cell.cache(x))
            x,mem=cell(x,mem,caches[i%2],i<2)
            if i%2:yield self.head(x)
    def forward(self,ids):return list(self.passes(ids))[-1]
def reload14(kind,seed):
    m=Twin(kind).cuda()
    vec=t.from_numpy(np.fromfile(dest/f'{kind}{seed}.bin',dtype='<f4')).cuda()
    assert vec.numel()==sum(p.numel() for p in m.parameters())
    nn.utils.vector_to_parameters(vec,m.parameters())
    return m.eval()
def fit14(kind,seed,idx,data,dev):
    t.manual_seed(seed)
    m=Twin(kind).cuda()
    opt=t.optim.AdamW(m.parameters(),lr=.003,fused=True)
    best=100
    elapsed=0
    peak=0
    for epoch in range(6):
        t.cuda.synchronize()
        t.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        for batch in idx[epoch*100:(epoch+1)*100]:
            v=data[batch]
            y=v[:,1:].flatten()
            losses=[F.cross_entropy(p.flatten(0,1),y,reduction='none') for p in m.passes(v[:,:-1])]
            err=losses[0].detach()>2
            # Give later passes extra supervision on initially hard tokens.
            loss=.1*losses[0].mean()+.2*losses[1].mean()+.2*losses[2].mean()+.5*losses[3].mean()
            loss+=.05*((losses[3]-losses[0].detach()+.1).relu()*err).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(),1.)
            opt.step()
        t.cuda.synchronize()
        elapsed+=time.perf_counter()-start
        peak=max(peak,t.cuda.max_memory_allocated())
        metric=score(m,dev)[0]
        if metric<best:
            chosen=(epoch+1)*100
            best=metric
            nn.utils.parameters_to_vector(m.parameters()).detach().cpu().numpy().tofile(dest/f'{kind}{seed}.bin')
    print(kind,seed,chosen,best,elapsed,peak,flush=True)
if __name__=='__main__':
    print(t.__version__,t.cuda.get_device_name())
    data,dev=a[:900000].cuda(),a[900000:1000000].cuda()
    for seed in range(3):
        idx=batches(seed)
        for kind in ('full','plain'):fit14(kind,seed,idx,data,dev)
