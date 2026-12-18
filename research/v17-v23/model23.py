"""V23. One application of a 2^30 by 2^30 weight matrix per input."""
from model22 import (ROOT,ALPHABET,encode,TEXT,t,nn,F,np,hashlib,Path,math,re,
                     make_train,device_data,windows,address,score,serialize)
import json

OUT=ROOT/'v23'
NAMES=('kron','diag','identity','linear')
SIZES=dict(kron=40736,diag=40736,identity=38176,linear=38176,gru=40952)
BOOKS={
    'sawyer':(74,'74D77384B123A6360DB9AB58463CFF8B38DF8525FBDC6000C81EE388E1F3CF10'),
    'hound':(2852,'AEA75DFB3977A0A0222F838593C45DFBCB1AF9FBB7BF5B60B1F13D5E452CBCF7'),
    'douglass':(23,'234C15348A66919BAD1D534CDD48EE8DDF91F50115A706CBEFAA8EDD049672FD')}

def external(name):
    if name=='shakespeare':return encode(TEXT[1000000:])
    num,sha=BOOKS[name]
    raw=(OUT/'data'/f'pg{num}.txt').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=sha.lower():raise ValueError('book checksum mismatch')
    body=raw.decode('utf-8-sig').split('*** START OF',1)[1].split('***',1)[1].split('*** END OF',1)[0]
    return encode(re.sub(r'\s+',' ',body.translate({8216:39,8217:39,8220:34,8221:34,8212:45})))

def excluded_products(g):
    """Product along axis zero excluding each index, even if an entry vanishes."""
    parts=g.unbind()
    left=[parts[0]]
    for v in parts[1:-1]:
        left.append(left[-1]*v)
    right=parts[-1]
    out=[left[-1]]
    for i in range(len(parts)-2,0,-1):
        out.append(left[i-1]*right)
        right=right*parts[i]
    out.append(right)
    return t.stack(out[::-1])

def contract(x,m,diag=False):
    """x [batch,n,d], m [r,n,d,d]. Normalization cancels R and d powers."""
    r,n,d,d0=m.shape
    b=x.shape[0]
    assert n>=2 and d==d0 and x.shape==(b,n,d)
    a=m.permute(1,3,0,2).reshape(n,d,r*d)
    v=t.bmm(x.transpose(0,1),a).reshape(n,b,r,d)
    if diag:
        vv=v.square()
        z=(vv*excluded_products(vv.mean(-1,keepdim=True))).sum(2)
    else:
        g=(v@v.transpose(2,3))*(1./d)
        z=(v*(excluded_products(g)@v)).sum(2)
    return (d*z/z.sum(-1,keepdim=True)-1).transpose(0,1)

def identity(h):
    v=(1+h.view(-1,10,8)).square()
    return (v*8/v.sum(-1,keepdim=True)-1).flatten(1)

class Net(nn.Module):
    def __init__(self,kind):
        super().__init__()
        if kind not in NAMES:raise ValueError(kind)
        self.kind=kind
        self.emb=nn.Embedding(64,44)
        self.gru=nn.GRU(44,80,batch_first=True)
        self.head=nn.Linear(80,64,bias=False)
        if kind in ('kron','diag'):
            self.M=nn.Parameter(t.eye(8)[None,None]+.07*t.randn(4,10,8,8))
        self.native=False
        assert sum(p.numel() for p in self.parameters())==SIZES[kind]
    def hidden(self,x):
        return self.gru(self.emb(x))[1][0]
    def features(self,h):
        if self.kind=='linear':return h
        if self.kind=='identity':return identity(h)
        if self.native:
            from fused23 import pool
            return pool(h.contiguous(),self.M,self.kind)
        return contract(1+h.view(-1,10,8),self.M,self.kind=='diag').flatten(1)
    def forward(self,x):
        return self.head(self.features(self.hidden(x)))

def load(kind,raw,device='cpu',native=False):
    if kind=='gru':
        from model22 import load as old
        return old(kind,raw,device)
    model=Net(kind)
    flat=t.from_numpy(np.frombuffer(raw,'<f4').copy())
    if flat.numel()!=SIZES[kind] or not t.isfinite(flat).all():raise ValueError('invalid weights')
    nn.utils.vector_to_parameters(flat,model.parameters())
    model.native=native
    return model.eval().to(device)

def checkpoint(kind,seed,folder='main'):
    if kind not in SIZES or not 0<=seed<=999:raise ValueError('bad checkpoint')
    base=ROOT/'v22'/'main' if kind=='gru' else OUT/folder
    path=base/f'{kind}_{seed}.bin'
    raw=path.read_bytes()
    meta=json.loads(path.with_suffix('.json').read_bytes())
    if len(raw)!=SIZES[kind]*4 or meta['kind']!=kind or meta['seed']!=seed or hashlib.sha256(raw).hexdigest()!=meta['sha']:
        raise ValueError(f'checkpoint mismatch for {path.name}')
    return raw,meta
