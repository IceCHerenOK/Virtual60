from vq import *
def tune(n,i,b,x,v):
    raw=(folder/f'{n}{i}-{b}.pq').read_bytes()
    end=168+4*((1<<b)+16)
    # Recover code indices by decoding a dictionary of basis tags.
    tags=np.zeros(((1<<b)+16,2),'<f2')
    tags[:1<<b,0]=np.arange(1<<b)
    tags[1<<b:,1]=np.arange(1,17)
    ids=decode5(raw[:168]+tags.tobytes()+raw[end:]).view(-1,2).long()
    c=nn.Parameter(t.from_numpy(np.frombuffer(raw[168:end],'<f2').astype('f').reshape(-1,2)))
    def build():
        return (c[ids[:,0]]+F.pad(c[-16:],(0,0,1,0))[ids[:,1]]).view(640,64)
    t.testing.assert_close(build(),decode5(raw))
    teacher=t.from_numpy(weights(model(n,i))).reshape(640,64)
    target=forward(x,teacher,n)
    opt=t.optim.Adam([c],lr=.005 if b==8 else .012)
    best=100
    t.manual_seed(i)
    for j in range(121):
        if j%30==0:
            blob=raw[:168]+c.detach().half().numpy().tobytes()+raw[end:]
            metric=measure(*v,decode5(blob),n)[0]
            if metric<best:
                best=metric
                step=j
                (folder/f'{n}{i}-{b}.tuned').write_bytes(blob)
        if j==120:break
        ix=t.randint(len(x),(2048,))
        pred=forward(x[ix],build(),n)
        loss=F.cross_entropy(pred,target[ix].softmax(1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    print(n,i,b,step,best,flush=True)
if __name__=='__main__':
    for n in ('kron','dense'):
        x=inputs(train[0][:131072],n)
        v=inputs(val[0],n),val[1]
        for i in range(5):
            for b in (8,4):tune(n,i,b,x,v)
