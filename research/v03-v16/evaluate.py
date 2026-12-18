from experiment import *
from functools import reduce
def load(n,i):
    m=Kron() if n=='kron' else Dense()
    m.load_state_dict(t.load(f'{n}{i}.pt',weights_only=True))
    return m.eval()
def external():
    raw=Path('alice.txt').read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='01b38ea4c710a84bc18d0bd41271a5a1a92b94e97b2812f4dece97d4a694725e'
    body=raw.decode('utf8').split('*** START OF')[1].split('***',1)[1].split('*** END OF')[0]
    body=body.translate(str.maketrans({'?':"'",'?':"'",'?':'"','?':'"','?':'-'}))
    body=re.sub(r'\s+',' ',body)
    clean=''.join(c for c in body if c in alphabet)
    print('characters retained',len(clean),'of',len(body))
    return windows(t.tensor([alphabet.index(c) for c in clean]))
def verify():
    m=load('kron',0).double()
    a=m.logweights.weight[:120,0].reshape(30,2,2)
    small=a[:9].exp()
    full=reduce(t.kron,small)
    row,col=217,411
    direct=full[row,col]
    fast=t.stack([a[j,(row>>(8-j))&1,(col>>(8-j))&1] for j in range(9)]).sum().exp()
    grad=lambda z:t.autograd.grad(z,a,retain_graph=True)[0]
    t.testing.assert_close(direct,fast)
    t.testing.assert_close(grad(direct),grad(fast))
    print('512x512 absolute error',float((direct-fast).detach().abs()),'gradient max',float((grad(direct)-grad(fast)).abs().max()))
    x=test[0][:128]
    w=m.logweights.weight.detach().exp()
    prod=t.ones(128,64,dtype=t.double)
    for j in range(30):
        r=x[:,j//6]>>(5-j%6)&1
        c=x[:,4+j//6]>>(5-j%6)&1
        prod*=w[4*j+r*2+c]
    for j in range(7):prod*=w[120+j*64+x[:,j+2]]
    prod*=w[568+x[:,8]%8]
    ref=m.head(t.log1p(prod))
    actual=m(keys(x))
    t.testing.assert_close(actual,ref)
    print('30 factors direct logits max error',float((actual-ref).detach().abs().max()))
if __name__=='__main__':
    verify()
    for title,d in [('Alice',external()),('Shakespeare',test)]:
        for n in ('dense','kron'):
            batch=data(d,n)
            metrics=np.array([score(load(n,i),batch) for i in range(5)])
            print(title,n,len(d[0]),metrics,'mean',metrics.mean(0),'sd',metrics.std(0,ddof=1))
