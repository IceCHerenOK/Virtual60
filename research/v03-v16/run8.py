from common8 import *
from transformers import AutoConfig
from transformers.modeling_utils import no_init_weights
import ctypes as ct, argparse
nn=t.nn
P,I=ct.c_void_p,ct.c_int
dll=ct.CDLL(str(base/'v8/kernels8.dll'))
dll.project.argtypes=[P,P,P,I,I,I,I,I,I,P]
dll.lookup8.argtypes=[P,P,P,I,I,P]
def ptr(x):
    assert x.is_cuda and x.is_contiguous()
    return x.data_ptr()
class Packed(nn.Module):
    def __init__(self,data,n,k,g,bias=None,split=0):
        super().__init__()
        self.register_buffer('packed',data)
        self.n,self.k,self.g,self.bias,self.split=n,k,g,bias,split
    def forward(self,x):
        x=x.contiguous()
        assert x.dtype==t.float16 and x.size(-1)==self.k
        y=x.new_empty((*x.shape[:-1],self.n))
        def call(offset,start,n,b):
            err=dll.project(ptr(self.packed)+offset,ptr(x),ptr(y)+start*2,x.numel()//self.k,n,self.k,self.n,self.g,b,t.cuda.current_stream().cuda_stream)
            if err:raise RuntimeError(err)
        if self.split:
            call(0,0,self.split,4)
            call(self.split*476,self.split,self.n-self.split,3)
        else:call(0,0,self.n,4)
        if self.bias is not None:y.add_(self.bias)
        return y
class Embed(nn.Module):
    def __init__(self,head):
        super().__init__()
        self.head=head
    def forward(self,ids):
        ids=ids.long().contiguous()
        y=t.empty((*ids.shape,896),device=ids.device,dtype=t.float16)
        err=dll.lookup8(ptr(self.head.packed),ptr(ids),ptr(y),ids.numel(),self.head.split,t.cuda.current_stream().cuda_stream)
        if err:raise RuntimeError(err)
        return y
@t.inference_mode()
def load():
    raw=bytearray(Path('v8/qwen.v8').read_bytes())
    assert raw[:4]==b'V8GS' and len(raw)==249977088
    split,layout=json.loads(raw[4:4096].decode())
    assert split==16384 and len(layout)==168 and set(layout)=={64,128}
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
        setattr(m.model.get_submodule(parent),attr,Packed(take(n*k//g*(4+g//2)),n,k,g,l.bias))
    m.register_buffer('offsets',take(24*896*2).view(t.float16).view(24,896))
    assert pos==len(raw)
    m.cuda().eval()
    assert all(v.is_cuda for v in [*m.parameters(),*m.buffers()])
    print('GPU weights and buffers',sum(v.numel()*v.element_size() for v in [*m.parameters(),*m.buffers()]),'allocator',t.cuda.memory_allocated(),flush=True)
    return m
def correction(m):
    def hook(i):
        def fn(layer,args,out):return (out[0]+m.offsets[i],)+out[1:]
        return fn
    return [layer.register_forward_hook(hook(i)) for i,layer in enumerate(m.model.layers)]
@t.inference_mode()
def test(m):
    ids=t.tensor([[1,16383,16384,151935]],device='cuda')
    emb=m.model.embed_tokens(ids)
    for layer in [m.lm_head]+[next(l for l in m.modules() if isinstance(l,Packed) and l.g==g and not l.split) for g in (64,128)]:
        x=t.randn(9,layer.k,device='cuda',dtype=t.float16)
        y=layer(x)
        for j,r in enumerate([1,16383,16384,151935] if layer.split else [0,layer.n-1]):
            b=3 if layer.split and r>=layer.split else 4
            g=layer.g
            offset=(layer.split*476+(r-layer.split)*364 if b==3 else r*layer.k//g*(4+g//2))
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
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--eval',action='store_true')
    p.add_argument('--correct',action='store_true')
    p.add_argument('--prompt',default='The capital of France is')
    a=p.parse_args()
    tok=setup()
    m=load()
    with t.inference_mode():
        if a.eval:
            test(m)
            print('plain')
            evaluate(m,tok)
            print('corrected')
            correction(m)
            evaluate(m,tok)
        else:
            if a.correct:correction(m)
            ids=tok(a.prompt,return_tensors='pt').to('cuda')
            out=m.generate(**ids,max_new_tokens=24,do_sample=False,pad_token_id=tok.eos_token_id)
            print(tok.decode(out[0]),'peak',t.cuda.max_memory_allocated())
