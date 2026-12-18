"""Historical algorithm excerpt; private artifact loaders and launchers excluded."""
from .model24 import *
from .pack24 import load_file, SPEC
from .lang23 import parse

@t.inference_mode()
def witness(path):
    p=Path(path)
    m,tok,_,_,_=load_file(p,'cpu',False)
    spec=parse(SPEC.decode())
    assert spec.entries==1<<60 and spec.rows==1<<30
    phrase='Кварцевый флюгер мерит шаги.'
    x=t.tensor([tok.encode(phrase,add_special_tokens=False).ids])
    h=norm(m.contextual(x)[:,-1],m.n1)
    a=(h.tanh()*.5).reshape(-1,80)
    z=kron24(a,m.M)
    mat=m.M.numpy().astype('f8')
    ref=np.stack([spec.pool(spec.apply(mat,1+v.reshape(10,8).astype('f8'))) for v in a.numpy()])
    error=float(abs(z.numpy()-ref.reshape(-1,80)).max())
    assert error<3e-5,error
    # One physical factor is reused at a fixed pair of base-8 digits.
    # A product with a zero factor has zero slope, so count actual support.
    term,axis,row,col=0,3,2,2
    support=math.prod(int(np.count_nonzero(mat[term,k])) for k in range(10) if k!=axis)
    rng=np.random.default_rng(202624)
    derivative=[]
    altered=mat.copy()
    altered[term,axis,row,col]+=.125
    for i in range(256):
        digits=rng.integers(0,8,(2,10))
        digits[0,axis],digits[1,axis]=row,col
        idx=int(digits.ravel()@(8**np.arange(19,-1,-1,dtype='i8')))
        exp=math.prod(mat[term,k,digits[0,k],digits[1,k]] for k in range(10) if k!=axis)/4
        got=(spec.at(altered,idx)-spec.at(mat,idx))/.125
        np.testing.assert_allclose(got,exp,atol=1e-14,rtol=1e-6)
        derivative.append(abs(got))
        idx2=idx+8**(19-axis)
        assert spec.at(altered,idx2)==spec.at(mat,idx2)
    before=m(x,True)
    m.M[term,axis,row,col]+=.125
    after=m(x,True)
    delta=after-before
    assert delta.abs().max()>0
    return dict(model_sha=sha(p),prompt=phrase,operator_entries=spec.entries,operator_scalars=mat.size,
            matrix_norm2=spec.inner(mat,mat),blocks=len(z),max_interpreter_difference=error,
            changed_factor=[term,axis,row,col],increment=.125,affected_entries=support,
            checked_in=256,checked_out=256,median_abs_slope=float(np.median(derivative)),
            max_logit_change=float(delta.abs().max()),changed_logits=int((delta!=0).sum()))
