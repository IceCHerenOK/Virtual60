from eval4 import holmes,csv
from vq import *
def shelley():
    raw=Path('frankenstein.txt').read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='2b97b7f8aad508649481d8dd4f6b54f9b965ddb3ba634e9151c815f537b49e42'
    body=raw.decode('utf8').split('*** START OF')[1].split('***',1)[1].split('*** END OF')[0]
    body=body.translate({8216:39,8217:39,8220:34,8221:34,8212:45})
    body=re.sub(r'\s+',' ',body)
    return windows(t.tensor([alphabet.index(c) for c in body if c in alphabet]))
with (folder/'results.csv').open('w',newline='') as f:
    out=csv.writer(f)
    out.writerow(['text','model','version','seed','bytes','bpc','acc'])
    for title,(x,y) in [('Shelley',shelley()),('Holmes',holmes()),('Alice',external()),('Pride',pride()),('Shakespeare',test)]:
        print(title,len(y),flush=True)
        for n in ('kron','dense'):
            k=inputs(x,n)
            for tag in ('fp32','v4','8.pq','8.tuned','4.tuned'):
                rows=[]
                for i in range(5):
                    if tag in ('fp32','v4'):
                        path,b=(Path(f'v3/{n}{i}-32.bin'),32) if tag=='fp32' else (root/f'{n}{i}.bin',4)
                        w=t.from_numpy(decode(path.read_bytes(),b)).reshape(640,64)
                    else:
                        path=folder/f'{n}{i}-{tag}'
                        w=decode5(path.read_bytes())
                    r=measure(k,y,w,n)
                    rows.append(r)
                    out.writerow([title,n,tag,i,path.stat().st_size,*r])
                print(n,tag,*np.mean(rows,0),flush=True)
                f.flush()
