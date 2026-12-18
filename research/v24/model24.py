"""Historical algorithm excerpt; private artifact loaders and launchers excluded."""
from .base24 import *
import torch as t
from torch import nn
import torch.nn.functional as F
from typing import NamedTuple

class Config(NamedTuple):
    emb:int
    groups:int
    dim:int
    layers:int
    heads:int
    ff:int
    frequent:int
    rank:int


CONFIG={
    10:Config(768,0,640,7,10,1792,8192,64),
    100:Config(320,80,320,7,5,832,4096,40),
    1000:Config(96,6,160,2,5,448,1024,24),
}


def table_bytes(c):
    return V*c.groups+512*c.emb if c.groups else 2*V*c.emb


class Dictionary:
    """Data for both directions of the frozen shared token projection."""
    def __init__(self,c,raw,prior):
        if len(raw)!=table_bytes(c) or len(prior)!=V:raise ValueError('bad table length')
        self.c=c
        self.raw=raw
        self.prior=prior
        self.bias=np.frombuffer(prior,'u1').astype('f')/16
        self.map=np.argsort(-self.bias,kind='stable')[:c.frequent].astype('i8')
        self.reverse=np.full(V,-1,dtype='i8')
        self.reverse[self.map]=np.arange(c.frequent)
        if c.groups:
            self.C=np.frombuffer(raw,'u1',V*c.groups).reshape(V,c.groups)
            self.B=np.frombuffer(raw,'<f2',offset=V*c.groups).reshape(c.groups,256,-1)
        else:
            self.E=np.frombuffer(raw,'<f2').reshape(V,c.emb)
    def __call__(self,ids):
        ids=np.asarray(ids,dtype=np.int64)
        if ids.ndim!=1 or np.any(ids<0) or np.any(ids>=V):raise ValueError('invalid token')
        if self.c.groups:
            return self.B[np.arange(self.c.groups),self.C[ids]].reshape(len(ids),self.c.emb).astype('f')
        return self.E[ids].astype('f')


def kron24(h,m):
    # Exact normalized marginals of the squared output. Pair terms r != s
    # are included. Avoid divisions by individual Gram entries.
    x=(1+h).view(-1,10,8)
    a=m.permute(1,3,0,2).reshape(10,8,32)
    v=t.bmm(x.transpose(0,1),a).reshape(10,len(x),4,8)
    g=(v@v.transpose(2,3))*.125
    p=g.unbind()
    left=[p[0]]
    for z in p[1:-1]:left.append(left[-1]*z)
    right=p[-1]
    excl=[left[-1]]
    for i in range(8,0,-1):
        excl.append(left[i-1]*right)
        right=right*p[i]
    excl.append(right)
    y=(v*(t.stack(excl[::-1])@v)).sum(2)
    return (8*y/y.sum(-1,keepdim=True)-1).transpose(0,1).reshape_as(h)


def norm(h,weight):
    h=h.float()
    return (h*t.rsqrt(h.square().mean(-1,keepdim=True)+1e-5))*weight


def linear(src,dst,scale=1.):
    m=nn.Linear(src,dst,bias=False)
    nn.init.normal_(m.weight,std=scale/math.sqrt(src))
    return m


class Block(nn.Module):
    def __init__(self,c):
        super().__init__()
        d=c.dim
        self.heads=c.heads
        self.na=nn.Parameter(t.ones(d))
        self.nf=nn.Parameter(t.ones(d))
        self.qkv=linear(d,d*3,.7)
        self.o=linear(d,d,.5/math.sqrt(c.layers))
        self.ff=linear(d,c.ff*2,.7)
        self.down=linear(c.ff,d,.5/math.sqrt(c.layers))
    def forward(self,h):
        b,n,d=h.shape
        q,k,v=self.qkv(norm(h,self.na)).view(b,n,3,self.heads,d//self.heads).permute(2,0,3,1,4).unbind()
        a=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        h=h+self.o(a.transpose(1,2).reshape(b,n,d))
        u,v=self.ff(norm(h,self.nf)).chunk(2,dim=-1)
        return h+self.down(F.silu(u)*v)


class Student(nn.Module):
    def __init__(self,scale):
        super().__init__()
        self.scale=scale
        c=self.c=CONFIG[scale]
        self.use_kron=True
        self.use_mlp=False
        self.native=False
        self.qmode=False
        self.E=self.B=self.C=None
        self.inp=linear(c.emb,c.dim,.7)
        self.codes=nn.Parameter(t.randn(c.frequent,c.rank))
        self.extra_in=linear(c.rank,c.dim,.32)
        self.pos=nn.Parameter(t.randn(T,c.dim)*.15)
        self.blocks=nn.ModuleList([Block(c) for _ in range(c.layers)])
        self.n1=nn.Parameter(t.ones(c.dim))
        self.n2=nn.Parameter(t.ones(c.dim))
        self.out=linear(c.dim,c.emb,.2)
        self.extra_out=linear(c.dim,c.rank,.1)
        self.M=nn.Parameter(t.eye(8)[None,None]+.07*t.randn(4,10,8,8))
        self.gate=nn.Parameter(t.full((c.dim,),.25))
    def bind(self,tbl,dtype=None,native=False):
        # Call AFTER moving the body to its target device. The reference
        # training route can cache a decoded matrix. Packed inference cannot.
        assert self.c==tbl.c
        dev=self.M.device
        if dtype is None:dtype=t.float16 if dev.type=='cuda' else t.float32
        if native:
            raise ValueError('native adapters not distributed in this source excerpt')
        self.native=native
        if native:
            if dev.type!='cuda' or dtype!=t.float16:raise ValueError('native mode requires FP16 CUDA')
            # Keep all large tensors in their stored precision on the deployment path.
            for layer in self.modules():
                if isinstance(layer,nn.Linear):layer.half()
            self.codes.requires_grad_(False)
            self.codes.data=self.codes.data.half()
        self.qmode=bool(native and self.c.groups)
        self.bias=t.from_numpy(tbl.bias).to(dev)
        self.top=t.from_numpy(tbl.map).to(dev)
        self.inverse=t.from_numpy(tbl.reverse).to(dev)
        if self.qmode:
            assert dev.type=='cuda' and dtype==t.float16
            self.C=t.from_numpy(tbl.C.copy()).to(dev)
            self.B=t.from_numpy(tbl.B.copy()).to(dev)
            self.E=None
        else:
            self.C=self.B=None
            if self.c.groups:
                self.E=t.from_numpy(tbl(np.arange(V))).to(dev,dtype)
            else:self.E=t.from_numpy(tbl.E.copy()).to(dev,dtype)
        return self
    def contextual(self,ids):
        b,n=ids.shape
        if not 1<=n<=T:raise ValueError('invalid context length')
        if self.qmode:
            import pq24
            e=pq24.lookup(ids.reshape(-1),self.C,self.B).view(b,n,-1)
        else:e=F.embedding(ids,self.E)
        k=self.inverse[ids]
        x=F.embedding(k.clamp_min(0),self.codes)*(k>=0).unsqueeze(-1)
        h=self.inp(e)+self.extra_in(x)+self.pos[:n]
        for layer in self.blocks:h=layer(h)
        return h
    def features(self,h):
        h=norm(h.reshape(-1,self.c.dim),self.n1)
        if self.use_mlp:
            a=h.reshape(-1,80)
            w,v=self.M.flatten().chunk(2)
            z=F.linear(F.silu(F.linear(a,w.view(16,80))),v.view(80,16))
            h=h+z.reshape_as(h)*self.gate
        elif self.use_kron:
            with t.autocast(h.device.type,enabled=False):
                a=(.5*h.tanh()).reshape(-1,80).contiguous()
                if self.native:
                    import fused23
                    z=fused23.pool(a,self.M,'kron')
                else:z=kron24(a,self.M)
                h=h+z.reshape_as(h)*self.gate
        return norm(h,self.n2)
    def project(self,h):
        y=self.out(h)*(self.c.emb**-.5)
        u=self.extra_out(h)*(self.c.rank**-.5)
        residual=F.linear(u,self.codes)
        if self.qmode:
            import pq24
            logits=pq24.project(y.half().contiguous(),self.C,self.B,self.bias)
        else:
            logits=F.linear(y,self.E,self.bias)
        logits.index_add_(1,self.top,residual.to(logits.dtype))
        return logits
    def forward(self,ids,last=False):
        h=self.contextual(ids)
        if last:h=h[:,-1]
        return self.project(self.features(h))


def encode_weights(model):
    a=nn.utils.parameters_to_vector(model.parameters()).detach().half().cpu().numpy()
    if not np.isfinite(a).all():raise ValueError('nonfinite weights')
    return a.tobytes()


@t.no_grad()
def decode_weights(model,blob):
    x=np.frombuffer(blob,'<f2')
    if x.size!=sum(p.numel() for p in model.parameters()) or not np.isfinite(x).all():
        raise ValueError('invalid weights')
    a=t.from_numpy(x.copy()).to(model.M.device,dtype=t.float32)
    i=0
    for p in model.parameters():
        p.copy_(a[i:i+p.numel()].reshape_as(p))
        i+=p.numel()
    return model
