from evaluate import *
def model(name,i):
    if name!='soft':return load(name,i)
    m=Dense()
    m.net[1]=nn.Softplus()
    m.load_state_dict(t.load(f'v3/soft{i}.pt',weights_only=True))
    return m.eval()
def weights(m):
    a,b=list(m.parameters())
    return t.cat([a.detach() if isinstance(m,Kron) else a.detach().T,b.detach().T]).numpy().ravel()
def grid(bits):
    if bits==8:return (np.arange(128,dtype=np.float32)/127)**2*8
    return np.array([0,.14,.32,.55,.85,1.3,2,3.3] if bits==4 else [.2,1.15],np.float32)
def encode(w,bits):
    if bits>=16:return w.astype('f'+str(bits//8)).tobytes()
    levels=grid(bits)
    codes=np.searchsorted((levels[1:]+levels[:-1])/2,abs(w))+np.signbit(w)*len(levels)
    return (codes.reshape(-1,8//bits)<<(bits*np.arange(8//bits))).sum(1).astype('u1').tobytes()
def decode(raw,bits):
    assert len(raw)==5120*bits
    if bits>=16:return np.frombuffer(raw,'f'+str(bits//8)).astype('f')
    levels=grid(bits)
    codes=(np.frombuffer(raw,'u1')[:,None]>>(bits*np.arange(8//bits))).ravel()%(1<<bits)
    return np.r_[levels,-levels][codes]
def restore(m,raw,bits):
    w=t.from_numpy(decode(raw,bits).reshape(640,64))
    a,b=list(m.parameters())
    with t.no_grad():
        a.copy_(w[:576] if isinstance(m,Kron) else w[:576].T)
        b.copy_(w[576:].T)
    return m
def pride():
    raw=Path('pride.txt').read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='3f6bb9d6f78e0293b56acd4714dd68cb7d6d1d293402031ce9d5a216bcaf9d75'
    body=raw.decode('utf8').split('*** START OF')[1].split('***',1)[1].split('*** END OF')[0]
    body=body.translate({8216:39,8217:39,8220:34,8221:34,8212:45})
    body=re.sub(r'\s+',' ',body)
    return windows(t.tensor([alphabet.index(c) for c in body if c in alphabet]))
if __name__=='__main__':
    import csv
    with open('v3/results.csv','w',newline='') as f:
        out=csv.writer(f)
        out.writerow(['corpus','model','bits','seed','bytes','bpc','acc'])
        for title,d in [('Alice',external()),('Shakespeare',test),('Pride',pride())]:
            print(title,len(d[0]),flush=True)
            for name in ['kron','dense','soft']:
                x,y=data(d,name)
                # Equivalent indexed first layer avoids allocating dense one-hot batches.
                if name!='kron':x=x+64*t.arange(9)
                for bits in (32,16,8,4,2):
                    rows=[]
                    for i in range(5):
                        m=model(name,i)
                        raw=encode(weights(m),bits)
                        path=Path(f'v3/{name}{i}-{bits}.bin')
                        path.write_bytes(raw)
                        restore(m,path.read_bytes(),bits)
                        assert encode(weights(m),bits)==raw
                        if name!='kron':
                            layer=nn.EmbeddingBag.from_pretrained(m.net[0].weight.T.contiguous(),mode='sum')
                            fast=nn.Sequential(layer,m.net[1],m.net[2])
                            t.testing.assert_close(fast(x[:64]),m(d[0][:64]),atol=2e-5,rtol=1e-5)
                            m=fast
                        r=score(m,(x,y))
                        rows.append(r)
                        out.writerow([title,name,bits,i,len(raw),*r])
                    print(name,bits,np.mean(rows,0),flush=True)
                    f.flush()
