from run10 import *
@t.inference_mode()
def train():
    tok=setup()
    teacher=original()
    student=load(mode='book')
    text=Path('input.txt').read_text(encoding='utf8')
    ids=t.tensor([tok.encode(text[j:j+3000])[:256] for j in range(0,1000000,25000)],device='cuda')
    R=12
    gains=[]
    # Capture pre-final-norm teacher outputs for each layer.
    targets=[]
    hooks=[l.register_forward_hook(lambda l,args,out:targets.append(out[0])) for l in teacher.model.layers]
    teacher.model(ids,use_cache=False)
    for h in hooks:h.remove()
    del teacher
    factors=t.zeros(24,2,R,D,device='cuda',dtype=t.float16)
    student.factors=factors
    def fit(i):
        def fn(layer,args,out):
            z=out[0]
            x=z.flatten(0,1).float()
            y=targets[i].flatten(0,1).float()-x
            scale=x.square().mean(1,True).sqrt().clamp_min(1e-5)
            # Fit residuals in relative units; reserve the last eight sequences for validation.
            a=x/scale
            b=y/scale
            n=8192
            gram=a[:n].T@a[:n]
            gram.diagonal().add_(gram.diagonal().mean()*.25)
            cross=a[:n].T@b[:n]
            sol=t.cholesky_solve(cross,t.linalg.cholesky(gram))
            cov=cross.T@sol
            # Leading eigenvectors via subspace iteration.
            v=t.randn(D,24,device='cuda')
            for _ in range(8):v=t.linalg.qr(cov@v).Q
            _,basis=t.linalg.eigh(v.T@cov@v)
            v=(v@basis[:,-R:]).contiguous()
            u=sol@v
            pred=a[n:]@u
            alpha=((pred*(b[n:]@v)).sum(0)/pred.square().sum(0).clamp_min(1e-10)).clamp(0,1.1)
            score=(2*pred*alpha*(b[n:]@v)-(pred*alpha).square()).sum(0)
            order=score.argsort(descending=True)
            gains.append(score[order])
            factors[i,0].copy_((u*alpha)[:,order].T)
            factors[i,1].copy_(v[:,order].T)
            print('fit',i,score.sum().item(),flush=True)
            return after(i,student)(layer,args,out)
        return fn
    for i,layer in enumerate(student.model.layers):layer.register_forward_hook(fit(i))
    student.model(ids,use_cache=False)
    score=t.stack(gains)
    score[:,:4]=float('inf')
    indices=score.flatten().topk(208).indices
    ranks=t.bincount(indices//R,minlength=24).tolist()
    x=t.cat([factors[i,:,:r].reshape(-1,D) for i,r in enumerate(ranks)]).float()
    # Joint PCA basis shared across layers. Store signed 8-bit directions.
    z=F.normalize(x)
    _,_,v=t.pca_lowrank(z,q=40,center=False,niter=5)
    basis=v[:,:32].T.contiguous()
    scales=(basis.abs().amax(1,True)/127).half()
    codes=(basis/scales).round().clamp(-127,127).to(t.int8)
    base=codes.float()*scales
    coeff=(x@base.T).half()
    approx=coeff.float()@base
    def residual(err):
        a=err.view(-1,64)
        s=(a.abs().amax(1,True)/7).clamp_min(1e-6).half()
        c=(a/s).round().clamp(-7,7)
        d=(c+7).byte()
        return s,d[:,::2]|(d[:,1::2]<<4),(s*c).reshape_as(err)
    scale,packed,rec=residual(x-approx)
    direct=residual(x)[2]
    print('ranks',ranks,'relative squared error direct/shared',float((x-direct).square().sum()/x.square().sum()),float((x-approx-rec).square().sum()/x.square().sum()))
    raw=Path('v10/qwen.v10').read_bytes()
    blob=b'V11D'+raw[4:SIZE]+raw[-19200:]+bytes(ranks)
    for arr in [scales,codes,coeff,scale,packed]:
        blob+=arr.cpu().numpy().tobytes()
    print('bytes',len(blob))
    assert len(blob)<=250000000
    Path('v11/qwen.v11').write_bytes(blob)
    t.save(x.cpu(),'v11/reference.pt')
if __name__=='__main__':train()
