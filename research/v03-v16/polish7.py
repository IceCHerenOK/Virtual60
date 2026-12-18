from group7 import *
def polish(raw,x,w):
    p=np.frombuffer(raw[8:72],'u1').astype(int)
    g=raw[4]
    b=unpack(raw[72:392],4)
    q=decode7(raw)
    step=t.zeros_like(q)
    pos=392
    blocks=[]
    for k in range(1,7):
        r=int(sum(b==k))
        if not r:continue
        end=pos+r*32//g
        a=unpack(raw[pos:end],4)
        blocks.append((k,raw[pos:end]))
        pos=end+r*k*8
        step[b==k]=(2*gains[a,None].expand(-1,g)/(2**k-1)).reshape(r,64)[:,np.argsort(p)]
    limit=t.tensor((2**b-1)/2,dtype=t.float32)[:,None]
    h=hidden(x,q,'kron')
    target=forward(x,w,'kron')
    prob=target.softmax(1)
    # Weighted least squares approximation to teacher KL for each vocabulary column.
    for j in range(64):
        v=prob[:,j:j+1]
        A=h.T@(h*v)
        y=target[:,j]
        rhs=h.T@(v.flatten()*y)
        u=q[576:,j]
        for _ in range(4):
            for r in range(64):
                z=u[r]+(rhs[r]-A[r]@u)/A[r,r].clamp_min(.01)
                s=step[576+r,j]
                d=limit[576+r,0]
                u[r]=((z/s+d).round().clamp(0,2*d.item())-d)*s
    codes=(q/step+limit).round().long().numpy()[:,p]
    blob=raw[:392]
    for k,a in blocks:
        bits=(codes[b==k].ravel()[:,None]>>np.arange(k))&1
        blob+=a+np.packbits(bits,bitorder='little').tobytes()
    t.testing.assert_close(decode7(blob),q)
    return blob
x=inputs(train[0][:16384],'kron')
v=inputs(val[0],'kron'),val[1]
for i in range(5):
    raw=(dest/f'kron{i}-20480.gs').read_bytes()
    w=t.from_numpy(weights(model('kron',i))).reshape(640,64)
    new=polish(raw,x,w)
    print(i,*[measure(*v,decode7(r),'kron') for r in [raw,new]],flush=True)
    (dest/f'kron{i}.weighted').write_bytes(new)
