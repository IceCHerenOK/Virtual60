from vq import *
dest=Path('v6')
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
def encode6(w,f,g,perm):
    p=order(w,f) if perm else t.arange(64)
    x=w[:,p]
    opts=[quantize(x,g,b) for b in range(2,7)]
    err=t.stack([r[0] for r in opts],1)*f[:,None]
    # Allocate 8 bytes per extra bit for a row of 64 weights.
    budget=(20480-8-64-320-20480//g)//8
    b=np.full(640,2)
    costs=err.numpy()
    rows=np.arange(640)
    for _ in range(budget-1280):
        j=costs[rows,b-2]-costs[rows,np.minimum(b-1,4)]
        j[b==6]=-np.inf
        b[j.argmax()]+=1
    raw=struct.pack('<4sBBH',b'V6GS',g,1,640)+bytes(p.tolist())+pack(b,4)
    for k,(_,a,c) in enumerate(opts,2):
        select=np.repeat(b==k,64//g)
        if not select.any():continue
        raw+=pack(a[select],4)
        bits=(c[select].numpy().ravel()[:,None]>>np.arange(k))&1
        raw+=np.packbits(bits,bitorder='little').tobytes()
    assert len(raw)==20480
    return raw
def decode6(raw):
    magic,g,v,n=struct.unpack('<4sBBH',raw[:8])
    p=np.frombuffer(raw[8:72],'u1')
    b=unpack(raw[72:392],4)
    if len(raw)!=20480 or magic!=b'V6GS' or v!=1 or n!=640 or g not in (4,8,16) or sorted(p)!=list(range(64)) or min(b)<2 or max(b)>6:raise ValueError('bad format')
    pos=392
    x=t.zeros(640,64)
    for k in range(2,7):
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
if __name__=='__main__':
    for n in ('kron','dense'):
        k=inputs(train[0][:65536],n)
        f=t.bincount(k.flatten(),minlength=576).float()/len(k)
        v=inputs(val[0],n),val[1]
        for i in range(5):
            w=t.from_numpy(weights(model(n,i))).reshape(640,64)
            # Approximate sensitivity by input frequency and hidden activation energy.
            freq=t.cat([f,hidden(k,w,n).square().mean(0)]).clamp_min(.00001)
            for g in (4,8,16):
                for flag in (0,1):
                    raw=encode6(w,freq,g,flag)
                    path=dest/f'{n}{i}-{g}-{flag}.gs'
                    path.write_bytes(raw)
                    z=decode6(path.read_bytes())
                    print(n,i,g,flag,*measure(*v,z,n),flush=True)
