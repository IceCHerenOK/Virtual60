from transformer12 import *
folder=Path('v13')
def jane():
    raw=Path('jane.txt').read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='13414dee2951c3ee731d76d2ffd822016b2479c892162760c5d0eb2aa5fa7631'
    text=raw.decode('utf8').split('*** START OF')[1].split('***',1)[1].split('*** END OF')[0]
    text=re.sub(r'\s+',' ',text.translate({8216:39,8217:39,8220:34,8221:34,8212:45}))
    return t.tensor([alphabet.index(c) for c in text if c in alphabet])
class Loop(nn.Module):
    def __init__(self,depth=10):
        super().__init__()
        self.depth=depth
        self.emb=nn.Embedding(64,64)
        self.pos=nn.Parameter(t.randn(L,64)*.08)
        self.source=nn.LayerNorm(64)
        self.kv=nn.Linear(64,128,bias=False)
        self.query=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,64,bias=False))
        self.proj=nn.Linear(64,64,bias=False)
        self.pre=nn.LayerNorm(64)
        self.ff=nn.Sequential(nn.Linear(64,128,bias=False),nn.GELU(),nn.Linear(128,64,bias=False))
        self.generator=nn.Sequential(nn.Linear(64,8),nn.Tanh(),nn.Linear(8,64))
        self.norm=nn.LayerNorm(64)
        self.head=nn.Linear(64,64,bias=False)
    def start(self,ids,offset=0):
        b,l=ids.shape
        x=self.emb(ids)+self.pos[offset:offset+l]
        k,v=self.kv(self.source(x)).view(b,l,2,4,16).permute(2,0,3,1,4).unbind()
        return x,k,v
    def update(self,x,k,v,causal=True):
        b,l,_=x.shape
        q=self.query(x).view(b,l,4,16).transpose(1,2)
        att=F.scaled_dot_product_attention(q,k,v,is_causal=causal)
        ctx=self.proj(att.transpose(1,2).reshape(b,l,64))
        h=self.pre(x+ctx)
        return ctx+self.ff(h),self.generator(h)
    def step(self,x,anchor,k,v,causal=True):
        delta,g=self.update(x,k,v,causal)
        return x+g.sigmoid()*(anchor+delta-x)
    def logits(self,x):return self.head(self.norm(x))
    def forward(self,ids,aux=False):
        anchor,k,v=self.start(ids)
        x=anchor
        preds=[]
        for i in range(self.depth):
            x=self.step(x,anchor,k,v)
            if aux and i+1 in (2,5) and i+1<self.depth:preds.append(self.logits(x))
        last=self.logits(x)
        return preds+[last] if aux else last
def restore(depth,seed):
    m=Loop(depth).cuda()
    vec=t.from_numpy(np.fromfile(folder/f'loop{depth}-{seed}.bin',dtype='<f4')).cuda()
    assert vec.numel()==sum(p.numel() for p in m.parameters())
    nn.utils.vector_to_parameters(vec,m.parameters())
    return m.eval()
def fitloop(depth,seed,idx,data,dev):
    t.manual_seed(seed)
    m=Loop(depth).cuda()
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
            preds=m(v[:,:-1],True)
            losses=[F.cross_entropy(p.flatten(0,1),v[:,1:].flatten()) for p in preds]
            loss=losses[-1] if depth==1 else .15*losses[0]+.25*losses[1]+.6*losses[2]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(),1.)
            opt.step()
        t.cuda.synchronize()
        elapsed+=time.perf_counter()-start
        peak=max(peak,t.cuda.max_memory_allocated())
        val=score(m,dev)[0]
        if val<best:
            chosen=(epoch+1)*100
            best=val
            nn.utils.parameters_to_vector(m.parameters()).detach().cpu().numpy().tofile(folder/f'loop{depth}-{seed}.bin')
    print(depth,seed,chosen,best,elapsed,peak,flush=True)
if __name__=='__main__':
    print(t.__version__,t.cuda.get_device_name())
    data,dev=a[:900000].cuda(),a[900000:1000000].cuda()
    for seed in range(3):
        idx=batches(seed)
        for depth in (1,10):fitloop(depth,seed,idx,data,dev)
