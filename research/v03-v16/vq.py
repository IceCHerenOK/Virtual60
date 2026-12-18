from qat import *
import struct
folder=Path('v5')
folder.mkdir(exist_ok=True)
def pack(a,b):
    v=np.asarray(a,dtype=np.uint32).reshape(-1,8//b)
    assert v.max()<2**b
    return (v<<(b*np.arange(8//b))).sum(1).astype('u1').tobytes()
def unpack(raw,b):
    return ((np.frombuffer(raw,'u1')[:,None]>>(b*np.arange(8//b))).ravel()%(1<<b)).astype('int64')
def nearest(x,c):
    return (c.square().sum(1)-2*x@c.T).argmin(1)
def learn(x,k):
    c=x[t.randperm(len(x))[:k]].clone()
    for _ in range(20):
        ids=nearest(x,c)
        count=t.bincount(ids,minlength=k)
        means=t.zeros_like(c).index_add_(0,ids,x)/count[:,None].clamp_min(1)
        c=t.where(count[:,None]>0,means,c)
    return c
def encode5(w,b,freq):
    # Reserve dictionary prefix for low precision rows.
    size=2560*b
    cost=8+160+4*((1<<b)+16)
    high=96
    low=(cost+16*high+2*b-1)//(2*b)
    order=t.argsort(freq)
    mode=t.ones(640,dtype=t.long)
    mode[order[:low]]=0
    mode[order[-high:]]=2
    x=w.view(640,32,2)
    small=learn(x[mode==0].reshape(-1,2),1<<(b//2))
    other=x[mode!=0].reshape(-1,2)
    c=t.cat([small,learn(other,(1<<b)-len(small))])
    for _ in range(8):
        i=nearest(other,c)
        count=t.bincount(i,minlength=len(c))
        new=t.zeros_like(c).index_add_(0,i,other)/count[:,None].clamp_min(1)
        c=t.where(count[:,None]>0,new,c)
        c[:len(small)]=small
    c=c.half().float()
    ids=t.empty(640,32,dtype=t.long)
    ids[mode==0]=nearest(x[mode==0].reshape(-1,2),small.half().float()).view(-1,32)
    ids[mode!=0]=nearest(other,c).view(-1,32)
    res=(x[mode==2]-c[ids[mode==2]]).reshape(-1,2)
    d=learn(res,16).half().float()
    j=nearest(res,d)
    raw=struct.pack('<4sBBH',b'V5PQ',b,1,640)+pack(mode,2)+t.cat([c,d]).half().numpy().tobytes()
    for m in range(3):raw+=pack(ids[mode==m],b//2 if m==0 else b)
    raw+=pack(j,4)
    assert len(raw)<=size
    return raw
def decode5(raw):
    magic,b,version,n=struct.unpack('<4sBBH',raw[:8])
    if (magic,version,n)!=(b'V5PQ',1,640) or b not in (4,8):raise ValueError('header')
    mode=unpack(raw[8:168],2)
    if max(mode)>2:raise ValueError('mode')
    pos=168+4*((1<<b)+16)
    c=np.frombuffer(raw[168:pos],'<f2').astype('f').reshape(-1,2)
    w=np.zeros((640,32,2),'f')
    for m,bits in enumerate((b//2,b,b,4)):
        mask=mode==min(m,2)
        end=pos+int(mask.sum())*4*bits
        ids=unpack(raw[pos:end],bits).reshape(-1,32)
        w[mask]+=c[ids+(1<<b if m==3 else 0)]
        pos=end
    if len(raw)!=pos:raise ValueError('length')
    return t.from_numpy(w.reshape(640,64))
if __name__=='__main__':
    for n in ('kron','dense'):
        k=inputs(train[0][:65536],n)
        freq=t.bincount(k.flatten(),minlength=576).float()
        freq=t.cat([freq,t.full((64,),float(freq.max()+1))])
        v=inputs(val[0],n),val[1]
        for i in range(5):
            w=t.from_numpy(weights(model(n,i))).reshape(640,64)
            for b in (8,4):
                t.manual_seed(i)
                raw=encode5(w,b,freq)
                p=folder/f'{n}{i}-{b}.pq'
                p.write_bytes(raw)
                print(n,i,b,len(raw),measure(*v,decode5(p.read_bytes()),n),flush=True)
