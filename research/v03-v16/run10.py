from run9 import *
import run9
SIZE=249719040
VOC=2048
R=3
D=896
def after(i,model):
    def correct(layer,args,out):
        z=out[0]
        u,v=model.factors[i]
        # Synthesize the correction from three learned directions per token.
        z=z+(z@u.T)@v+model.offsets[i]
        return (z,)+out[1:]
    return correct
def embhook(layer,args,out):
    ids=args[0]
    idx=layer.routes[ids.clamp_max(VOC-1)]
    slot=t.where(ids<VOC,idx,0).long()
    if hasattr(layer,'pieces'):
        return out+layer.dictionary[layer.pieces[slot].long()].flatten(-2)
    return out+layer.dictionary[slot]
def attach_emb(m,book,ids):
    layer=m.model.embed_tokens
    layer.register_buffer('dictionary',book)
    layer.register_buffer('routes',ids.long())
    return layer.register_forward_hook(embhook)
@t.inference_mode()
def load(path='v10/qwen.v10',mode='full'):
    raw=bytearray(Path(path).read_bytes())
    assert len(raw)==249996288 and raw[:4]==b'V10D'
    m=load_base(raw)
    p=SIZE
    def read(shape):
        nonlocal p
        n=math.prod(shape)
        z=t.frombuffer(raw,offset=p,count=n,dtype=t.float16).cuda().view(shape)
        p+=n*2
        return z
    m.register_buffer('factors',read((24,2,R,D)))
    book=read((64,8))
    codes=t.frombuffer(raw,offset=p,dtype=t.uint8).cuda()
    ids=codes[:VOC]
    pieces=codes[VOC:].view(144,112)
    assert pieces.max()<64
    assert ids.max()<144 and len(ids)==VOC
    if mode!='layers':
        attach_emb(m,book,ids)
        layer=m.model.embed_tokens
        layer.routes=ids
        layer.register_buffer('pieces',pieces)
    if mode!='book':
        for i,layer in enumerate(m.model.layers):layer.register_forward_hook(after(i,m))
    assert all(v.is_cuda for v in [*m.parameters(),*m.buffers()])
    return m

@t.inference_mode()
def load_base(raw):
    split,layout=json.loads(raw[4:4096].decode())
    assert split==36864 and len(layout)==168 and set(layout)=={128}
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
    assert pos==SIZE
    m.cuda().eval()
    assert all(v.is_cuda for v in [*m.parameters(),*m.buffers()])
    print('GPU base before adapters',sum(v.numel()*v.element_size() for v in [*m.parameters(),*m.buffers()]),'allocator',t.cuda.memory_allocated(),flush=True)
    return m
