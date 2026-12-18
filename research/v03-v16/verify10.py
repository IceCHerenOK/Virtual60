from run10 import *
@t.inference_mode()
def verify():
    setup()
    m=load()
    raw=Path('v10/qwen.v10').read_bytes()
    assert Path('v9/qwen.v9').read_bytes()[4:]==raw[4:SIZE]
    print('GPU buffers including factors and packed dictionary',sum(v.numel()*v.element_size() for v in [*m.parameters(),*m.buffers()]))
    x=t.randn((16,D),device='cuda')
    err=0
    for u,v in m.factors.float():
        ref=x@(u.T@v)
        actual=(x@u.T)@v
        err=max(err,(ref-actual).abs().max().item())
        t.testing.assert_close(ref,actual,atol=2e-5,rtol=2e-5)
    print('max low rank error FP32',err)
    ids=t.arange(2050,device='cuda')[None]
    plain=Embed(m.lm_head)(ids)
    fixed=m.model.embed_tokens(ids)
    layer=m.model.embed_tokens
    expanded=layer.dictionary[layer.pieces.long()].reshape(144,D)
    ref=plain.clone()
    ref[:,:VOC]+=expanded[layer.routes.long()]
    t.testing.assert_close(fixed,ref,rtol=0,atol=0)
    assert (plain!=fixed).any(-1).sum()==143
    print('verified 143 corrections')
verify()
