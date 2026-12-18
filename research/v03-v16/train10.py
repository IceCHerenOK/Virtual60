from run10 import *
@t.inference_mode()
def train():
    tok=setup()
    teacher=original()
    student=run9.load()
    text=Path('input.txt').read_text(encoding='utf8')
    ids=t.tensor([tok.encode(text[j:j+3000])[:256] for j in range(0,1000000,25000)],device='cuda')
    keys=t.arange(VOC,device='cuda')[None]
    errors=(teacher.model.embed_tokens(keys)-student.model.embed_tokens(keys))[0].float()
    freq=t.bincount(ids[:32].flatten(),minlength=VOC)[:VOC].float()
    top=(freq*errors.square().sum(1)).topk(143).indices
    rows=errors[top].reshape(-1,8)
    mass=freq[top].repeat_interleave(112)
    book=t.cat([t.zeros_like(rows[:1]),rows[t.randperm(len(rows))[:63]]])
    for _ in range(24):
        labels=t.cdist(rows,book).argmin(1)
        total=t.zeros(64,device='cuda').index_add_(0,labels,mass)
        book=t.zeros_like(book).index_add_(0,labels,rows*mass[:,None])/total[:,None].clamp_min(1)
        book[0]=0
    pieces=t.cat([t.zeros(1,112,device='cuda',dtype=t.long),labels.reshape(-1,112)])
    route=t.zeros(VOC,device='cuda',dtype=t.long)
    route[top]=t.arange(1,144,device='cuda')
    attach_emb(student,book.half()[pieces].reshape(144,D),route)
    print('nonzero fragments',int((labels!=0).sum()),'active tokens',int((pieces!=0).any(1).sum()))
    # Capture pre-final-norm teacher outputs for each layer.
    targets=[]
    hooks=[l.register_forward_hook(lambda l,args,out:targets.append(out[0])) for l in teacher.model.layers]
    teacher.model(ids,use_cache=False)
    for h in hooks:h.remove()
    del teacher
    factors=t.zeros(24,2,R,D,device='cuda',dtype=t.float16)
    student.register_buffer('factors',factors)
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
            v=t.randn(D,10,device='cuda')
            for _ in range(8):v=t.linalg.qr(cov@v).Q
            _,basis=t.linalg.eigh(v.T@cov@v)
            v=(v@basis[:,-R:]).contiguous()
            u=sol@v
            pred=(a[n:]@u)@v.T
            alpha=((pred*b[n:]).sum()/pred.square().sum().clamp_min(1e-10)).clamp(0,1)
            factors[i,0].copy_(u.T*alpha)
            factors[i,1].copy_(v.T)
            print(i,round(alpha.item(),4),float(b[n:].square().mean()),float((b[n:]-pred*alpha).square().mean()),flush=True)
            return after(i,student)(layer,args,out)
        return fn
    for i,layer in enumerate(student.model.layers):layer.register_forward_hook(fit(i))
    student.model(ids,use_cache=False)
    raw=Path('v9/qwen.v9').read_bytes()
    codes=t.cat([route,pieces.flatten()]).byte()
    blob=b'V10D'+raw[4:]+factors.cpu().numpy().tobytes()+book.half().cpu().numpy().tobytes()+codes.cpu().numpy().tobytes()
    assert len(blob)==249996288 and t.isfinite(factors).all()
    Path('v10/qwen.v10').write_bytes(blob)
    print('saved',len(blob))
if __name__=='__main__':train()
