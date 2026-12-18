from run8 import *
class Packed(nn.Module):
    def __init__(self,data,n,k,g,bias=None,split=0):
        super().__init__()
        self.bits=4
        self.register_buffer('packed',data)
        self.n,self.k,self.g,self.bias,self.split=n,k,g,bias,split
    def forward(self,x):
        x=x.contiguous()
        assert x.dtype==t.float16 and x.size(-1)==self.k
        y=x.new_empty((*x.shape[:-1],self.n))
        def call(offset,start,n,b):
            err=dll.project(ptr(self.packed)+offset,ptr(x),ptr(y)+start*2,x.numel()//self.k,n,self.k,self.n,self.g,b,t.cuda.current_stream().cuda_stream)
            if err:raise RuntimeError(err)
        if self.split and self.split<self.n:
            call(0,0,self.split,4)
            call(self.split*476,self.split,self.n-self.split,3)
        else:call(0,0,self.n,self.bits)
        if self.bias is not None:y.add_(self.bias)
        return y

@t.inference_mode()
def load():
    raw=bytearray(Path('v9/table.v9').read_bytes())
    assert raw[:4]==b'V9TB' and len(raw)==249590016
    split,layout=json.loads(raw[4:4096].decode())
    assert split==151936 and len(layout)==168 and set(layout)=={3,4}
    cfg=AutoConfig.from_pretrained(root,local_files_only=True)
    with no_init_weights():
        m=AutoModelForCausalLM.from_config(cfg,torch_dtype=t.float16,attn_implementation='sdpa')
    pos=4096
    def take(count):
        nonlocal pos
        z=t.frombuffer(raw,offset=pos,count=count,dtype=t.uint8).cuda()
        pos+=count
        return z
    for name,w in m.named_parameters():
        if w.ndim==1:w.copy_(take(w.numel()*2).view(t.float16).cpu())
    modules=[(name,l) for name,l in m.model.named_modules() if isinstance(l,nn.Linear)]
    assert len(modules)==168
    m.lm_head=Packed(take(split*476+(151936-split)*364),151936,896,128,split=split)
    m.model.embed_tokens=Embed(m.lm_head)
    for (name,l),g in zip(modules,layout):
        n,k=l.weight.shape
        parent,attr=name.rsplit('.',1)
        proj=Packed(take(n*k//128*(4+16*g)),n,k,128,l.bias)
        proj.bits=g
        setattr(m.model.get_submodule(parent),attr,proj)
    m.register_buffer('offsets',take(24*896*2).view(t.float16).view(24,896))
    assert pos==len(raw)
    m.cuda().eval()
    assert all(v.is_cuda for v in [*m.parameters(),*m.buffers()])
    print('GPU weights and buffers',sum(v.numel()*v.element_size() for v in [*m.parameters(),*m.buffers()]),'allocator',t.cuda.memory_allocated(),flush=True)
    return m
@t.inference_mode()
def test(m):
    ids=t.tensor([[1,36863,36864,151935]],device='cuda')
    emb=m.model.embed_tokens(ids)
    for layer in [m.lm_head]+[next(l for l in m.modules() if isinstance(l,Packed) and l.bits==g and not l.split) for g in (3,4)]:
        x=t.randn(9,layer.k,device='cuda',dtype=t.float16)
        y=layer(x)
        for j,r in enumerate([1,36863,36864,151935] if layer.split else [0,layer.n-1]):
            b=layer.bits
            g=layer.g
            offset=r*layer.k//g*(4+g*b//8)
            z=layer.packed[offset:offset+layer.k//g*(4+g*b//8)].cpu().view(-1,4+g*b//8)
            meta=z[:,:4].contiguous().view(t.float16).float()
            bits=(z[:,4:,None].int()>>t.arange(8))&1
            c=(bits.reshape(-1,g,b)*(1<<t.arange(b))).sum(2)
            v=(meta[:,0:1]+meta[:,1:]*c).half().flatten().cuda()
            if layer.split:t.testing.assert_close(emb[0,j],v,atol=0,rtol=0)
            ref=x.float()@v.float()
            if layer.bias is not None:ref+=layer.bias[r]
            t.testing.assert_close(y[:,r].float(),ref,rtol=.003,atol=.001)
            t.testing.assert_close(layer(x[:1])[0,r],y[0,r])
    print('CUDA checks passed')