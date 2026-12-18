import torch as t, numpy as np, hashlib, time
from torch import nn
t.set_num_threads(4)
raw=open('input.txt','rb').read()
assert hashlib.sha256(raw).hexdigest()=='86c4e6aa9db7c042ec79f339dcB96d42b0075e16b8fc2e86bf0ca57e2dc565ed'.lower()
s=raw.decode().replace('$','&')
alphabet=sorted(set(s))
assert len(alphabet)==64
a=t.tensor([alphabet.index(c) for c in s])
def windows(x):
    w=x.unfold(0,10,1)
    return w[:,:9].contiguous(),w[:,9].contiguous()
train=windows(a[:900000])
val=windows(a[900000:1000000])
test=windows(a[1000000:])
def compile_rules(spec):
    rules=[]
    for line in spec.splitlines():
        p=line.split()
        assert p[0]=='xor' and len(p)>1
        ids=list(map(int,p[1:]))
        assert all(0<=i<9 for i in ids)
        rules.append(ids)
    assert len(rules)==10
    return rules
class Field(nn.Module):
    def __init__(self,rules):
        super().__init__()
        self.rules=rules
        self.table=nn.Parameter(t.zeros(640,64))
    def forward(self,x):
        keys=[]
        for k,r in enumerate(self.rules):
            z=x[:,r[0]]
            for j in r[1:]: z=z^x[:,j]
            keys.append(z+64*k)
        return self.table[t.stack(keys,1)].sum(1)
class Dense(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(576,64,bias=False),nn.ReLU(),nn.Linear(64,64,bias=False))
    def forward(self,x):
        return self.net(nn.functional.one_hot(x,64).float().flatten(1))
@t.no_grad()
def score(m,data):
    x,y=data
    rows=t.cat([m(b) for b in x.split(2048)])
    return nn.functional.cross_entropy(rows,y).item()/np.log(2),(rows.argmax(1)==y).float().mean().item()
if __name__=='__main__':
    print('samples',*[len(d[0]) for d in (train,val,test)])
    for seed in range(3):
        for name in ['field','dense','control']:
            t.manual_seed(seed)
            m=Dense() if name=='dense' else Field(compile_rules(open(name+'.v60').read()))
            assert sum(p.numel() for p in m.parameters())==40960
            opt=t.optim.Adam(m.parameters(),lr=.01 if name=='dense' else .03)
            g=t.Generator().manual_seed(seed)
            best=float('inf')
            start=time.time()
            for epoch in range(3):
                for i in t.randperm(len(train[0]),generator=g).split(1024):
                    loss=nn.functional.cross_entropy(m(train[0][i]),train[1][i])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                v=score(m,val)[0]
                if v<best:
                    best=v
                    state={k:p.clone() for k,p in m.state_dict().items()}
                    chosen=epoch+1
            m.load_state_dict(state)
            if name=='field' and seed==0: np.save('table.npy',m.table.detach().numpy())
            print(seed,name,chosen,'val %.5f test %.5f acc %.5f seconds %.2f'%(best,*score(m,test),time.time()-start),flush=True)
