import time,copy,unicodedata,re
from train import *
from pathlib import Path
t.set_num_threads(4)
# Pair the 30 bits of the last five characters with the preceding five.
def keys(x):
    shifts=t.arange(5,-1,-1)
    bits=((x[:,:,None]>>shifts)&1).flatten(1)
    pairs=2*bits[:,:30]+bits[:,24:]
    return t.cat([pairs+4*t.arange(30),120+x[:,2:]+64*t.arange(7),568+x[:,8:]%8],1)
class Kron(nn.Module):
    def __init__(self):
        super().__init__()
        self.logweights=nn.EmbeddingBag(576,64,mode='sum')
        nn.init.normal_(self.logweights.weight,std=.04)
        self.head=nn.Linear(64,64,bias=False)
    def forward(self,k):
        # log(1 + product of positive factors), stable even for large products
        return self.head(nn.functional.softplus(self.logweights(k)))
def data(d,name):
    x,y=d
    if name=='kron': return keys(x),y
    return x,y
def fit(name,seed,lr):
    t.manual_seed(seed)
    m=Kron() if name=='kron' else Dense()
    assert sum(p.numel() for p in m.parameters())==40960
    opt=t.optim.Adam(m.parameters(),lr=lr)
    g=t.Generator().manual_seed(seed)
    best=float('inf')
    x,y=sets[name][0]
    for e in range(4):
        for i in t.randperm(len(x),generator=g).split(2048):
            loss=nn.functional.cross_entropy(m(x[i]),y[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
        v=score(m,sets[name][1])[0]
        if v<best:
            best=v
            state=copy.deepcopy(m.state_dict())
            epoch=e+1
    print(seed,name,lr,epoch,round(best,6),flush=True)
    return best,state
if __name__=='__main__':
    sets={n:[data(d,n) for d in (train,val)] for n in ('dense','kron')}
    for seed in range(5):
        for n in sets:
            _,state=min((fit(n,seed,lr) for lr in (.005,.015)),key=lambda p:p[0])
            t.save(state,f'{n}{seed}.pt')
