from group7 import *
def refine(raw,w,x,gram,n):
    g=raw[4]
    p=np.frombuffer(raw[8:72],'u1').astype(int)
    b=unpack(raw[72:392],4)
    q=decode7(raw)
    scales=t.zeros(640,64//g,dtype=t.long)
    codes=t.zeros(640,64,dtype=t.long)
    inv=np.argsort(p)
    def sweep(start,A,rhs):
        u=q[start:start+len(A)]
        for j in range(len(A)):
            i=j+start
            z=u[j]+(rhs[j]-A[j]@u)/A[j,j].clamp_min(.01)
            _,a,c=quantize(z[p],g,int(b[i]))
            scales[i]=a
            codes[i]=c.flatten()
            d=2**int(b[i])-1
            u[j]=((c-d/2)*(2*gains[a,None]/d)).flatten()[inv]
    rhs=gram@w[:576]
    for _ in range(2):sweep(0,gram,rhs)
    h=hidden(x,q,n)
    y=forward(x,w,n)
    A=h.T@h
    for _ in range(4):sweep(576,A,h.T@(y+(h@q[576:]-y).mean(1,keepdim=True)))
    blob=raw[:392]
    for k in range(1,7):
        if not (b==k).any():continue
        bits=(codes.numpy()[b==k].ravel()[:,None]>>np.arange(k))&1
        blob+=pack(scales.numpy()[b==k],4)+np.packbits(bits,bitorder='little').tobytes()
    t.testing.assert_close(decode7(blob),q)
    return blob
if __name__=='__main__':
    for n in ('kron','dense'):
        x=inputs(train[0][:32768],n)
        z=t.zeros(len(x),576).scatter_(1,x,1.)
        gram=z.T@z
        v=inputs(val[0],n),val[1]
        for i in range(5):
            w=t.from_numpy(weights(model(n,i))).reshape(640,64)
            freq=t.cat([z.mean(0),hidden(x,w,n).square().mean(0)]).clamp_min(.00001)
            for size in (20480,10240):
                opts=[]
                for g in (8,16):
                    raw=encode7(w,freq,g,True,size)
                    opts.extend([raw,refine(raw,w,x,gram,n)])
                if size==20480:
                    opts.append(b'V7GS'+Path(f'v6/{n}{i}.best').read_bytes()[4:])
                scores=[measure(*v,decode7(a),n)[0] for a in opts]
                j=int(np.argmin(scores))
                (dest/f'{n}{i}-{size}.gs').write_bytes(opts[j])
                print(n,i,size,j,scores,flush=True)
