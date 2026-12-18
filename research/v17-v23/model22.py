"""A 9-symbol context plus 1 target symbol form a 60-bit tensor address."""
from model21 import ROOT,ALPHABET,encode,TEXT,t,nn,F,np,hashlib,Path,math,re
import chain22
R=chain22.DEFAULT_RANKS
OUT=ROOT/'v22'
NAMES=('chain','state','dense64','gen','elman','gru')
BOOKS={
'dracula':(345,'96CD16EACDBFEBAE8FDDA5591F66E0CC8EE76BE18E0CD1ACA02BC00615782D28'),
'carol':(46,'8C36B93723D454982DF045EC0EFDF2664E5A48E6B5E2F670E883575F75AD0CC8'),
'origin':(1228,'362142CB7C6F90850477520CFE2A62FE423AE92EA8EB6D9CD8B30DDB39DE60B9')}
def external(name):
    if name=='shakespeare':return encode(TEXT[1000000:])
    num,sha=BOOKS[name]
    raw=(OUT/'data'/f'pg{num}.txt').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=sha.lower():raise ValueError('book checksum mismatch')
    body=raw.decode('utf-8-sig').split('*** START OF',1)[1].split('***',1)[1].split('*** END OF',1)[0]
    return encode(re.sub(r'\s+',' ',body.translate({8216:39,8217:39,8220:34,8221:34,8212:45})))
def windows(x):
    v=x.unfold(0,10,1)
    return v[:,:9].contiguous(),v[:,9].contiguous()
def make_train():
    return windows(encode(TEXT[:900000])),windows(encode(TEXT[900000:1000000]))
def device_data(x,device='cuda'):return tuple(v.to(device) for v in x)
def address(x):
    """Integer encoding is exact within signed 64-bit for context and target."""
    n=x.shape[1]
    assert n in (9,10)
    return (x.long()<<(6*t.arange(n-1,-1,-1,device=x.device))).sum(1)
def param(shape,std):return nn.Parameter(t.randn(*shape)*std)
def identity_stack(n):return nn.Parameter(t.eye(64)[None].repeat(n,1,1)*.86+t.randn(n,64,64)*.04)
class Net(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        if kind=='chain':
            self.cores=nn.ParameterList()
            for i,(l,r) in enumerate(zip(R,R[1:])):
                if i==0:x=.32+.23*t.randn(64,l,r)
                elif i==9:x=.20*t.randn(64,l,r)
                else:x=t.eye(l,r)[None]*.96+t.randn(64,l,r)*(.32/math.sqrt(l))
                self.cores.append(nn.Parameter(x))
        elif kind in ('state','elman'):
            self.u=param((64,64),.16)
            if kind=='state':self.g=nn.Parameter(.90+.16*t.randn(64,64))
            self.A=identity_stack(7 if kind=='state' else 8)
            self.head=param((64,64),.10)
        elif kind in ('dense64','gen'):
            self.register_buffer('offset',64*t.arange(9))
            if kind=='dense64':self.table=param((576,64),.08)
            else:
                self.shared=param((64,26),.2)
                self.maps=param((9,26,128),.08)
                self.scale=nn.Parameter(t.ones(9,1,128))
            self.output=nn.Linear(128 if kind=="gen" else 64,64,bias=False)
        elif kind=='gru':
            self.emb=nn.Embedding(64,44)
            self.gru=nn.GRU(44,84,batch_first=True)
            self.head=nn.Linear(84,64,bias=False)
        else:raise ValueError(kind)
        n=sum(p.numel() for p in self.parameters())
        assert n==(40952 if kind=='gru' else 40960),(n,kind)
    def forward(self,x):
        if self.kind=='chain':
            h=self.cores[0].index_select(0,x[:,0])
            for i in range(1,9):
                h=t.bmm(h,self.cores[i].index_select(0,x[:,i]))
            return h[:,0]@self.cores[9][:,:,0].T
        if self.kind=='state':
            u=F.embedding(x,self.u)
            g=F.embedding(x,self.g)
            h=u[:,1]+u[:,0]*g[:,1]
            for i in range(2,9):
                h=t.addcmul(u[:,i],h@self.A[i-2],g[:,i])
            return h@self.head.T
        if self.kind=='elman':
            u=F.embedding(x,self.u)
            h=u[:,0]
            for i in range(1,9):
                h=t.tanh(t.addmm(u[:,i],h,self.A[i-1]))
            return h@self.head.T
        if self.kind=='gru':
            return self.head(self.gru(self.emb(x))[1][0])
        table=self.table if self.kind=='dense64' else (t.tanh(self.shared@self.maps)*self.scale).flatten(0,1)
        return self.output(F.relu(F.embedding_bag(x+self.offset,table,mode='sum')))
def serialize(m):
    v=nn.utils.parameters_to_vector(m.parameters()).detach().cpu().numpy().astype('<f4')
    assert np.isfinite(v).all()
    return v.tobytes()
def load(kind,raw,device='cpu'):
    model=Net(kind)
    v=t.from_numpy(np.frombuffer(raw,'<f4').copy())
    if not t.isfinite(v).all() or len(v)!=sum(p.numel() for p in model.parameters()):raise ValueError('invalid weights')
    nn.utils.vector_to_parameters(v,model.parameters())
    return model.eval().to(device)

@t.inference_mode()
def score(fn,data,batch=8192,detail=False):
    x,y=data
    stats=t.zeros(2,dtype=t.float64,device=x.device)
    details=[]
    for a,b in zip(x.split(batch),y.split(batch)):
        logits=fn(a)
        loss=F.cross_entropy(logits,b,reduction='none')/math.log(2)
        correct=(logits.argmax(-1)==b).float()
        stats[0]+=loss.sum()
        stats[1]+=correct.sum()
        if detail:details.append(t.stack([loss,correct],1))
    result=(stats/len(y)).tolist()
    if not all(map(math.isfinite,result)):raise ArithmeticError('nonfinite scores')
    if detail:return result,t.cat(details)
    return result

