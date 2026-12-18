from quant import *
import torch.nn.functional as F
root=Path('v4')
root.mkdir(exist_ok=True)
levels=t.tensor(grid(4))
cuts=(levels[1:]+levels[:-1])/2
def rounded(w):
    return w.sign()*levels[t.bucketize(w.abs(),cuts)]
def inputs(x,n):
    return keys(x) if n=='kron' else x+64*t.arange(9)
def hidden(x,w,n):
    z=F.embedding_bag(x,w[:576],mode='sum')
    return F.softplus(z) if n=='kron' else F.relu(z)
def forward(x,w,n):
    return hidden(x,w,n)@w[576:]
def measure(x,y,w,n):
    with t.no_grad():
        pred=t.cat([forward(b,w,n) for b in x.split(4096)])
        return F.cross_entropy(pred,y).item()/np.log(2), (pred.argmax(1)==y).float().mean().item()
def compensate(x,w,q,n):
    # Discrete coordinate descent minimizing centered teacher logit error.
    h=hidden(x,q,n)
    target=forward(x,w,n)
    gram=h.T@h
    out=q[576:].clone()
    for _ in range(5):
        target2=target+(h@out-target).mean(1,keepdim=True)
        rhs=h.T@target2
        for j in range(64):
            out[j]=rounded(out[j]+(rhs[j]-gram[j]@out)/gram[j,j].clamp_min(.001))
    return t.cat([q[:576],out])
def fit(n,i,x,y,v):
    t.manual_seed(i)
    w=t.from_numpy(weights(model(n,i))).reshape(640,64)
    p=nn.Parameter(w.clone())
    opt=t.optim.Adam([p],lr=.006)
    best=100
    def save(q,tag):
        nonlocal best
        z=measure(*v,q,n)[0]
        if z<best:
            best=z
            raw=encode(q.numpy().ravel(),4)
            assert len(raw)==20480 and np.array_equal(decode(raw,4),q.numpy().ravel())
            (root/f'{n}{i}.bin').write_bytes(raw)
            print(n,i,tag,round(z,6),flush=True)
    save(rounded(w),'base')
    for e in range(3):
        opt.param_groups[0]['lr']=[.006,.003,.001][e]
        # Progressively lock weights near quantization levels.
        for j in t.randperm(len(x)).split(4096):
            a=x[j]
            q=rounded(p.detach())
            z=p+(q-p).detach()
            logits=forward(a,z,n)
            teacher=forward(a,w,n)
            loss=.65*F.cross_entropy(logits,y[j])+.35*4*F.cross_entropy(logits/2,(teacher/2).softmax(1))
            loss+= [.01,.1,.4][e]*(p-q).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        q=rounded(p.detach())
        save(q,str(e))
        save(compensate(x[:32768],w,q,n),str(e)+'c')
if __name__=='__main__':
    for n in ('kron','dense'):
        x=inputs(train[0],n)
        v=inputs(val[0],n),val[1]
        for i in range(5):fit(n,i,x,train[1],v)
