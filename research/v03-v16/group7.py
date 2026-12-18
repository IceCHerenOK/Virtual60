from vq import *
dest=Path('v7')
dest.mkdir(exist_ok=True)
gains=t.logspace(-1.3,1,16).half().float()
def order(w,f):
    # Nearest neighbours of magnitude profiles, weighted by row usage.
    z=w.abs()*f[:,None].sqrt()
    sim=F.normalize(z.T)@F.normalize(z.T).T
    ids=[int(sim.sum(1).argmax())]
    for _ in range(63):
        sim[:,ids[-1]]=-1
        ids.append(int(sim[ids[-1]].argmax()))
    return t.tensor(ids)
def quantize(x,g,b):
    x=x.reshape(-1,g)
    d=2**b-1
    step=2*gains[:,None,None]/d
    code=(x/step+d/2).round().clamp(0,d)
    pred=(code-d/2)*step
    err=(pred-x).square().sum(2)
    a=err.argmin(0)
    return err.amin(0).reshape(-1,64//g).sum(1),a,code[a,t.arange(len(x))].long()
def encode7(w,f,g,perm,size):
    p=order(w,f) if perm else t.arange(64)
    x=w[:,p]
    opts=[quantize(x,g,b) for b in range(1,7)]
    err=t.stack([r[0] for r in opts],1)*f[:,None]
    # Allocate 8 bytes per extra bit for a row of 64 weights.
    budget=(size-8-64-320-20480//g)//8
    b=np.ones(640,dtype=int)
    costs=err.numpy()
    rows=np.arange(640)
    for _ in range(budget-640):
        j=costs[rows,b-1]-costs[rows,np.minimum(b,5)]
        j[b==6]=-np.inf
        b[j.argmax()]+=1
    raw=struct.pack('<4sBBH',b'V7GS',g,1,640)+bytes(p.tolist())+pack(b,4)
    for k,(_,a,c) in enumerate(opts,1):
        select=np.repeat(b==k,64//g)
        if not select.any():continue
        raw+=pack(a[select],4)
        bits=(c[select].numpy().ravel()[:,None]>>np.arange(k))&1
        raw+=np.packbits(bits,bitorder='little').tobytes()
    assert len(raw)==size
    return raw
def decode7(raw):
    magic,g,v,n=struct.unpack('<4sBBH',raw[:8])
    p=np.frombuffer(raw[8:72],'u1')
    b=unpack(raw[72:392],4)
    if len(raw) not in (10240,20480) or magic!=b'V7GS' or v!=1 or n!=640 or g not in (4,8,16) or sorted(p)!=list(range(64)) or min(b)<1 or max(b)>6:raise ValueError('bad format')
    pos=392
    x=t.zeros(640,64)
    for k in range(1,7):
        r=int(sum(b==k))
        if not r:continue
        end=pos+r*32//g
        a=unpack(raw[pos:end],4)
        pos=end+r*k*8
        bits=np.unpackbits(np.frombuffer(raw[end:pos],'u1'),bitorder='little').reshape(-1,k)
        c=t.from_numpy(bits@(1<<np.arange(k))).reshape(-1,g)
        d=2**k-1
        x[b==k]=((c-d/2)*(2*gains[a,None]/d)).reshape(r,64)
    if pos!=len(raw):raise ValueError('length')
    return x[:,np.argsort(p)]
