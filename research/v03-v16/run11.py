from run10 import *
import run10
@t.inference_mode()
def load(path='v11/qwen.v11',direct=False):
    raw=bytearray(Path(path).read_bytes())
    assert len(raw)==249991640 and raw[:4]==b'V11D'
    m=load_base(raw)
    p=SIZE
    def read(shape,dtype=t.float16):
        nonlocal p
        n=math.prod(shape)
        z=t.frombuffer(raw,offset=p,count=n,dtype=dtype).cuda().view(shape)
        p+=n*z.element_size()
        return z
    book=read((64,8))
    ids=read((VOC,),t.uint8)
    pieces=read((144,112),t.uint8)
    assert ids.max()<144 and pieces.max()<64
    attach_emb(m,book,ids)
    layer=m.model.embed_tokens
    layer.routes=ids
    layer.register_buffer('pieces',pieces)
    ranks=list(raw[p:p+24])
    assert sum(ranks)==208 and min(ranks)>=4 and max(ranks)<=12
    p+=24
    scales=read((32,1))
    base=read((32,D),t.int8).float()*scales
    coeff=read((416,32))
    gain=read((416,14,1))
    code=read((416,14,32),t.uint8)
    assert p==len(raw)
    diff=t.stack([code&15,code>>4],-1).flatten(-2).float()-7
    f=(coeff.float()@base+(diff*gain).view(416,D)).half()
    if direct:
        x=t.load('v11/reference.pt',weights_only=True).cuda().view(-1,64)
        s=(x.abs().amax(1,True)/7).clamp_min(1e-6).half()
        f=(((x/s).round().clamp(-7,7))*s).half().view(416,D)
    m.register_buffer('generated',f)
    m.factors=[arr.view(2,r,D) for arr,r in zip(f.split([2*r for r in ranks]),ranks)]
    for i,layer in enumerate(m.model.layers):layer.register_forward_hook(after(i,m))
    assert all(v.is_cuda for v in [*m.parameters(),*m.buffers()])
    print('GPU buffers',sum(v.numel()*v.element_size() for v in [*m.parameters(),*m.buffers()]))
    return m
