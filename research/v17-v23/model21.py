"""Native grouped weights for a small causal language model.

No dense FFN parameter is trained in the three dictionary variants.
The expanded matrices are temporary training/reference tensors. Deployment
uses the language plan and the pair kernel in fused21.
"""
from pathlib import Path
import math, sys, os, struct, hashlib, re
from dataclasses import dataclass
import numpy as np
ROOT=Path(__file__).resolve().parent
import torch as t
from torch import nn
import torch.nn.functional as F

ROOT21=ROOT/'v21'
D=64
N_MATS=6
CONTEXT=64
LAYOUTS=('dense','scalar','direct','factor','tree')
RAW=(ROOT/'input.txt').read_bytes()
assert hashlib.sha256(RAW).hexdigest()=='86c4e6aa9db7c042ec79f339dcB96d42b0075e16b8fc2e86bf0ca57e2dc565ed'.lower()
TEXT=RAW.decode().replace('$','&')
ALPHABET=''.join(sorted(set(TEXT)))
assert len(ALPHABET)==64
INDEX={c:i for i,c in enumerate(ALPHABET)}
ALPHASH=hashlib.sha256(ALPHABET.encode()).digest()[:8]
def encode(text):
    return t.tensor([INDEX[c] for c in text if c in INDEX],dtype=t.long)
def training():
    return encode(TEXT[:900000]),encode(TEXT[900000:1000000])
CORPORA={
    'emma':(158,'532B122B4E6A76CC556D6FDCD729B5892F5C4CE4A1B7060B9F832ADFAD8680DC'),
    'moreau':(159,'6085AEF7B293DC0935974736F71E84C86952D5CB4CBAD977FDE942FFEBA98A31'),
    'earnest':(844,'1B8A58099BB1CDEF6A845277A4BACF2F4A268702C165BDE30124D4B5105D1851')}
def external(name):
    if name=='shakespeare':return encode(TEXT[1000000:])
    num,sha=CORPORA[name]
    raw=(ROOT21/'data'/f'pg{num}.txt').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=sha.lower():raise ValueError('corpus hash mismatch')
    body=raw.decode('utf-8-sig').split('*** START OF',1)[1].split('***',1)[1].split('*** END OF',1)[0]
    return encode(re.sub(r'\s+',' ',body.translate({8216:39,8217:39,8220:34,8221:34,8212:45})))
@dataclass(frozen=True)
class Spec:
    layout:str
    g:int
    h:int=256
    def __post_init__(self):
        if self.layout not in LAYOUTS or not 1<=self.h<=4096:raise ValueError('invalid shape or layout')
        if self.layout=='dense' and self.g!=16:raise ValueError('dense is stored as FP16')
        if self.layout=='scalar' and self.g not in (1,2,4):raise ValueError('invalid scalar bit count')
        if self.grouped and (self.g not in (4,8,16,32,64) or self.h%16):raise ValueError('invalid block shape')
    @property
    def grouped(self):return self.layout in ('direct','factor','tree')
    @property
    def c(self):return D//self.g
    @property
    def num_codes(self):
        if self.layout=='direct':return 6*self.h*self.c
        if self.layout=='factor':return 6*(self.h+self.c)
        if self.layout=='tree':return 6*(self.h//16+16+self.c)
        return 0
    @property
    def bank_bytes(self):
        if self.layout=='dense':return 6*self.h*D*2
        if self.layout=='scalar':return 6*self.h*(2+8*self.g)
        return self.num_codes+512*self.g
    @property
    def key(self):return f'{self.layout}-{self.g}-{self.h}'
    @classmethod
    def parse(cls,s):
        l,g,h=s.split('-')
        return cls(l,int(g),int(h))

def addresses(codes,s):
    """Expand only the block IDs for the differentiable training path."""
    if s.layout=='direct':return codes.view(6,s.h,s.c)
    row_code=codes[:-6*s.c]
    cols=codes[-6*s.c:].view(6,1,s.c)
    if s.layout=='factor':rows=row_code.view(6,s.h,1)
    else:
        hi=row_code[:-96].view(6,s.h//16,1)
        lo=row_code[-96:].view(6,1,16)
        rows=(hi^lo).view(6,s.h,1)
    return rows^cols

def combine_grad(d,s):
    """Sum effects of a bit flip over every block using that source bit."""
    if s.layout=='direct':return d.view(-1,8)
    col=d.sum(1).reshape(-1,8)
    row=d.sum(2)
    if s.layout=='factor':return t.cat((row.view(-1,8),col))
    row=row.view(6,s.h//16,16,8)
    return t.cat((row.sum(2).view(-1,8),row.sum(1).view(-1,8),col))

class BitAddress(t.autograd.Function):
    """Hard 8-bit forward. Local finite differences are an STE, not exact derivatives."""
    @staticmethod
    def forward(ctx,z,book,mask,spec):
        bytes_=((z>0).to(t.int32)*mask).sum(1,dtype=t.int32)
        ids=addresses(bytes_,spec).flatten().long()
        ctx.spec=spec
        ctx.save_for_backward(z,book,mask,ids)
        return book.index_select(0,ids).view(6,spec.h,64)
    @staticmethod
    def backward(ctx,grad):
        z,book,mask,ids=ctx.saved_tensors
        s=ctx.spec
        d=grad.reshape(-1,s.g)
        db=t.zeros_like(book).index_add_(0,ids,d)
        # One flip of any XOR factor always toggles that bit of the final byte.
        delta=book[t.arange(256,device=book.device)[:,None]^mask]-book[:,None,:]
        flip=t.bmm(delta.index_select(0,ids),d.unsqueeze(-1)).view(6,s.h,s.c,8)
        dz=combine_grad(flip,s)*t.where(z>0,-1.,1.)
        return dz,db,None,None

def scalar_parts(w,b):
    # Per-row symmetric quantization with no zero point, stored FP16 multiplier.
    if b==1:
        scale=w.abs().mean(-1,keepdim=True).clamp_min(1e-6)
        ids=(w>=0).to(w.dtype)
    else:
        m=2**b-1
        radius=w.abs().mean(-1,keepdim=True)*1.9 if b==2 else w.abs().amax(-1,keepdim=True)
        scale=radius.clamp_min(1e-6)/m
        ids=((w/scale+m)*.5).round().clamp(0,m)
    return ids,scale
def scalar_values(ids,scale,b):return (2*ids-(2**b-1))*scale

class TrainBank(nn.Module):
    def __init__(self,s,learn_codes=True):
        super().__init__()
        self.spec=s
        if s.grouped:
            self.book=nn.Parameter(t.randn(256,s.g)*.07)
            self.register_buffer('mask',1<<t.arange(8,dtype=t.int32))
            self.z=nn.Parameter(t.empty(s.num_codes,8).uniform_(-.25,.25),requires_grad=learn_codes)
        else:
            self.w=nn.Parameter(t.randn(6,s.h,D)*.07)
    def byte_codes(self):
        return ((self.z>0).to(t.int32)*self.mask).sum(1).to(t.uint8)
    def forward(self):
        s=self.spec
        if s.grouped:
            if self.z.requires_grad and self.training:
                return BitAddress.apply(self.z,self.book,self.mask,s)
            ids=addresses(self.byte_codes(),s).long()
            return self.book[ids].view(6,s.h,D)
        if s.layout=='dense':return self.w
        with t.no_grad():
            ids,scale=scalar_parts(self.w,s.g)
            q=scalar_values(ids,scale,s.g)
        return self.w+(q-self.w).detach()

class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm=nn.LayerNorm(D)
        self.pre=nn.LayerNorm(D)
        self.qkv=nn.Linear(D,3*D,bias=False)
        self.proj=nn.Linear(D,D,bias=False)
    def forward(self,x):
        b,l,_=x.shape
        q,k,v=self.qkv(self.norm(x)).view(b,l,3,4,16).permute(2,0,3,1,4).unbind()
        att=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        return x+self.proj(att.transpose(1,2).reshape(b,l,D))

class Core(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(D,D)
        self.pos=nn.Parameter(t.randn(CONTEXT,D)*.08)
        self.layers=nn.ModuleList(Layer() for _ in range(3))
        self.norm=nn.LayerNorm(D)
        self.head=nn.Linear(D,D,bias=False)
    def forward(self,ids,ff):
        x=self.emb(ids)+self.pos[:ids.shape[1]]
        for i,layer in enumerate(self.layers):
            x=layer(x)
            h=layer.pre(x).flatten(0,1)
            x=x+ff(h,i).view_as(x)
        return self.head(self.norm(x))

class Model(nn.Module):
    def __init__(self,s,learn_codes=True):
        super().__init__()
        self.core=Core()
        self.bank=TrainBank(s,learn_codes)
    def forward(self,ids):
        w=self.bank()
        return self.core(ids,lambda x,i:F.gelu(x@w[2*i].T)@w[2*i+1])

class Explicit(nn.Module):
    """Validation reference. Only this path may retain expanded matrices."""
    def __init__(self,core,weights):
        super().__init__()
        self.core=core
        self.register_buffer('w',weights)
    def forward(self,ids):
        return self.core(ids,lambda x,i:F.gelu(x@self.w[2*i].T)@self.w[2*i+1])

HEADER=struct.Struct('<8sBBHII8s32s4x')
MAGIC=b'V60.G021'
CORE_N=62336
def as_fp16(x):
    y=x.detach().cpu().numpy().astype('<f2')
    if not np.isfinite(y).all():raise ValueError('model contains invalid numbers')
    return y.tobytes()

@t.no_grad()
def pack(m):
    b=m.bank
    s=b.spec
    trunk=as_fp16(nn.utils.parameters_to_vector(m.core.parameters()))
    assert len(trunk)==CORE_N*2
    if s.grouped:raw=as_fp16(b.book)+b.byte_codes().cpu().numpy().tobytes()
    elif s.layout=='dense':raw=as_fp16(b.w)
    else:
        ids,scale=scalar_parts(b.w,s.g)
        k=8//s.g
        v=ids.cpu().numpy().astype('u1').reshape(-1,k)
        codes=np.bitwise_or.reduce(v<<(np.arange(k,dtype='u1')*s.g),1)
        raw=as_fp16(scale)+codes.tobytes()
    assert len(raw)==s.bank_bytes
    body=trunk+raw
    args=(MAGIC,LAYOUTS.index(s.layout),s.g,s.h,len(trunk),len(raw),ALPHASH)
    checksum=hashlib.sha256(HEADER.pack(*args,bytes(32))+body).digest()
    return HEADER.pack(*args,checksum)+body

def unpack(raw):
    if len(raw)<HEADER.size:raise ValueError('short file')
    magic,layout,g,h,nt,nb,alphabet,sha=HEADER.unpack_from(raw)
    if magic!=MAGIC or layout>=len(LAYOUTS) or nt!=2*CORE_N or alphabet!=ALPHASH:raise ValueError('bad header')
    s=Spec(LAYOUTS[layout],g,h)
    if nb!=s.bank_bytes or len(raw)!=HEADER.size+nt+nb:raise ValueError('invalid byte count')
    if hashlib.sha256(raw[:28]+bytes(32)+raw[60:]).digest()!=sha:raise ValueError('checksum')
    trunk=np.frombuffer(raw,'<f2',CORE_N,offset=HEADER.size).copy()
    body=raw[HEADER.size+nt:]
    count=256*s.g if s.grouped else 6*h*(64 if s.layout=='dense' else 1)
    fp=np.frombuffer(body,'<f2',count).copy()
    codes=np.frombuffer(body,'u1',offset=count*2).copy()
    if not np.isfinite(fp).all() or not np.isfinite(trunk).all():raise ValueError('nonfinite weights')
    if s.grouped:fp=fp.reshape(256,s.g)
    else:fp=fp.reshape(6,h,-1)
    return s,trunk,fp,codes

def core_from(trunk,device,half=False):
    # Loading a checkpoint must not consume the training RNG.
    with t.random.fork_rng(devices=[]):
        core=Core()
    v=t.from_numpy(trunk).to(device=device,dtype=t.float16 if half else t.float32)
    nn.utils.vector_to_parameters(v,core.parameters())
    return core.eval()

def explicit(raw,device='cpu'):
    s,trunk,fp,codes=unpack(raw)
    core=core_from(trunk,device)
    values=t.from_numpy(fp).float()
    if s.grouped:
        w=values[addresses(t.from_numpy(codes),s).long()].view(6,s.h,D)
    elif s.layout=='scalar':
        q=t.from_numpy(codes).long()
        ids=(q[:,None]>>t.arange(0,8,s.g))&((1<<s.g)-1)
        w=scalar_values(ids.reshape(6,s.h,D).float(),values,s.g)
    else:w=values
    return Explicit(core,w.to(device)).eval()

@t.inference_mode()
def score(m,data,batch=128):
    n=(len(data)-1)//CONTEXT*CONTEXT
    if n==0:raise ValueError('empty corpus')
    total=t.zeros(2,dtype=t.float64,device=data.device)
    for v in data[:n+1].unfold(0,CONTEXT+1,CONTEXT).split(batch):
        p=m(v[:,:-1]).float().flatten(0,1)
        y=v[:,1:].flatten()
        total[0]+=F.cross_entropy(p,y,reduction='sum')
        total[1]+=(p.argmax(1)==y).sum()
    return float(total[0]/n/math.log(2)),float(total[1]/n)
