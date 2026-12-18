from group6 import *
def refine(raw,w,x,gram,n):
    g=raw[4]
    p=np.frombuffer(raw[8:72],'u1').astype(int)
    b=unpack(raw[72:392],4)
    q=decode6(raw)
    step=t.zeros_like(q)
    pos=392
    blocks=[]
    for k in range(2,7):
        r=int(sum(b==k))
        if not r:continue
        end=pos+r*32//g
        a=unpack(raw[pos:end],4)
        blocks.append((k,raw[pos:end]))
        pos=end+r*k*8
        step[b==k]=(2*gains[a,None].expand(-1,g)/(2**k-1)).reshape(r,64)[:,np.argsort(p)]
    limit=t.tensor((2**b-1)/2,dtype=t.float32)[:,None]
    def sweep(start,A,rhs):
        u=q[start:start+len(A)]
        for j in range(len(A)):
            i=j+start
            z=u[j]+(rhs[j]-A[j]@u)/A[j,j].clamp_min(.01)
            u[j]=((z/step[i]+limit[i]).round().clamp(0,2*limit[i].item())-limit[i])*step[i]
    rhs=gram@w[:576]
    for _ in range(2):sweep(0,gram,rhs)
    h=hidden(x,q,n)
    y=forward(x,w,n)
    A=h.T@h
    for _ in range(4):sweep(576,A,h.T@(y+(h@q[576:]-y).mean(1,keepdim=True)))
    codes=(q/step+limit).round().long().numpy()[:,p]
    blob=raw[:392]
    for k,a in blocks:
        bits=(codes[b==k].ravel()[:,None]>>np.arange(k))&1
        blob+=a+np.packbits(bits,bitorder='little').tobytes()
    t.testing.assert_close(decode6(blob),q)
    return blob
if __name__=='__main__':
    for n in ('kron','dense'):
        x=inputs(train[0][:32768],n)
        z=t.zeros(len(x),576).scatter_(1,x,1.)
        gram=z.T@z
        v=inputs(val[0],n),val[1]
        for i in range(5):
            w=t.from_numpy(weights(model(n,i))).reshape(640,64)
            for g in (4,8,16):
                for flag in (0,1):
                    path=dest/f'{n}{i}-{g}-{flag}.gs'
                    raw=path.read_bytes()
                    alt=refine(raw,w,x,gram,n)
                    best=min((raw,alt),key=lambda r:measure(*v,decode6(r),n)[0])
                    path.with_suffix('.opt').write_bytes(best)
                    print(n,i,g,flag,int(best==alt),*measure(*v,decode6(best),n),flush=True)
