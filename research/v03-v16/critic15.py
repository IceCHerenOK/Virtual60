from twin14 import *
root15=Path('v15')
def study():
    raw=Path('study.txt').read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='8bbec71f9fa9c2acc9afe9be70560ca5f65c1bc95ef5af8252e9097f8d012497'
    text=raw.decode('utf8').split('*** START OF')[1].split('***',1)[1].split('*** END OF')[0]
    text=re.sub(r'\s+',' ',text.translate({8216:39,8217:39,8220:34,8221:34,8212:45}))
    return t.tensor([alphabet.index(c) for c in text if c in alphabet])
def critic():
    return nn.Sequential(nn.Linear(12,24),nn.SiLU(),nn.Linear(24,16),nn.SiLU(),nn.Linear(16,3)).cuda()
def features(z,prev,j):
    p=z.softmax(-1)
    q=prev.softmax(-1)
    top,ix=p.topk(3,-1)
    old,iy=q.topk(2,-1)
    a,b,c=top.unbind(-1)
    d,e=old.unbind(-1)
    return t.stack([a,b,c,a-b,-(p*z.log_softmax(-1)).sum(-1)/4,d,d-e,
        (a-d)*4,(p-q).abs().sum(-1)*3,(ix[...,0]!=iy[...,0]).float(),
        (a-q.gather(-1,ix[...,:1]).squeeze(-1))*4,t.full_like(a,j/3)],-1)
def observe(net,ps):
    return t.stack([net(features(z,ps[max(0,j-1)],j)) for j,z in enumerate(ps)],1)
def decide(obs,threshold,rollback=True):
    # Only observations through the selected stopping point affect the result.
    stop=obs[:,:,1]<=threshold
    stop[:,-1]=True
    last=stop.int().argmax(1)
    idx=t.arange(len(last),device=last.device)
    back=(last>0)&(obs[idx,last,2]>0)&rollback
    return last,last-back.long()
@t.no_grad()
def collect(m,data):
    groups=data.unfold(0,L+1,L)
    ps=t.cat([t.stack(list(m.passes(v[:,:-1])),2).flatten(0,1) for v in groups.split(128)])
    y=groups[:,1:].flatten()
    return ps,y
def fit(seed):
    t.manual_seed(seed)
    m=reload14('full',seed)
    ps,y=collect(m,a[900000:980000].cuda())
    ok=(ps.argmax(-1)==y[:,None]).float()
    nll=-ps.log_softmax(-1).gather(2,y[:,None,None].expand(-1,4,1)).squeeze(-1)
    utility=ok-.25*nll
    future=t.cat([utility[:,1:]-utility[:,:-1],t.zeros_like(ok[:,:1])],1)
    past=t.cat([t.zeros_like(ok[:,:1]),utility[:,:-1]-utility[:,1:]],1)
    feat=t.stack([features(ps[:,j],ps[:,max(0,j-1)],j) for j in range(4)],1)
    targets=t.stack([ok,10*future,10*past],2)
    net=critic()
    opt=t.optim.AdamW(net.parameters(),lr=.004,fused=True)
    for epoch in range(20):
        for i in t.randperm(len(y),device='cuda').split(2048):
            o=net(feat[i])
            loss=F.binary_cross_entropy_with_logits(o[:,:,0],targets[i,:,0])+F.mse_loss(o[:,:3,1],targets[i,:3,1])+F.mse_loss(o[:,1:,2],targets[i,1:,2])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    ps,y=collect(m,a[980000:1000000].cuda())
    with t.no_grad():
        obs=observe(net,ps.unbind(1))
        choices=[]
        for th in t.quantile(obs[:,:3,1].flatten(),t.linspace(0,1,101,device='cuda')).tolist():
            last,take=decide(obs,th)
            depth=float(2+2*last.float().mean())
            if depth>4:continue
            logits=ps[t.arange(len(y),device='cuda'),take]
            score=float((logits.argmax(-1)==y).float().mean()-.25*F.cross_entropy(logits,y))
            choices.append((score,th,depth))
        best,th,depth=max(choices)
        vec=nn.utils.parameters_to_vector(net.parameters())
        t.cat([vec,vec.new_tensor([th])]).cpu().numpy().tofile(root15/f'critic{seed}.bin')
        print(seed,len(y),len(vec),th,depth,best,flush=True)
def load15(seed):
    net=critic()
    raw=np.fromfile(root15/f'critic{seed}.bin',dtype='<f4')
    assert len(raw)==sum(v.numel() for v in net.parameters())+1
    nn.utils.vector_to_parameters(t.from_numpy(raw[:-1]).cuda(),net.parameters())
    return reload14('full',seed),net.eval(),float(raw[-1])
if __name__=='__main__':
    print(t.__version__,t.cuda.get_device_name())
    for seed in range(3):fit(seed)
