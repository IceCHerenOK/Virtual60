from eval4 import holmes,csv
from vq import *
def shelley():
    raw=Path('frankenstein.txt').read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='2b97b7f8aad508649481d8dd4f6b54f9b965ddb3ba634e9151c815f537b49e42'
    body=raw.decode('utf8').split('*** START OF')[1].split('***',1)[1].split('*** END OF')[0]
    body=body.translate({8216:39,8217:39,8220:34,8221:34,8212:45})
    body=re.sub(r'\s+',' ',body)
    return windows(t.tensor([alphabet.index(c) for c in body if c in alphabet]))
def moby():
    raw=Path('moby.txt').read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='b5e88b71a1cda068e9ab1d94344c9d932338ba6da1a66def97a1aecd9cfcc87d'
    body=raw.decode('utf8').split('*** START OF')[1].split('***',1)[1].split('*** END OF')[0]
    body=body.translate({8216:39,8217:39,8220:34,8221:34,8212:45})
    body=re.sub(r'\s+',' ',body)
    return windows(t.tensor([alphabet.index(c) for c in body if c in alphabet]))
from group6 import *
logs=[r.split() for r in Path('refine6.log').read_text().splitlines()]
tags=[f'{g}-{p}' for g in (4,8,16) for p in (0,1)]
for n in ('kron','dense'):
    vals={tag:np.mean([float(r[5]) for r in logs if r[0]==n and '-'.join(r[2:4])==tag]) for tag in tags}
    print(n,vals,flush=True)
    tag=min(vals,key=vals.get)
    for i in range(5):(dest/f'{n}{i}.best').write_bytes((dest/f'{n}{i}-{tag}.opt').read_bytes())
with (dest/'results.csv').open('w',newline='') as f:
    out=csv.writer(f)
    out.writerow(['text','model','version','seed','bytes','bpc','acc'])
    for title,fn in [('Moby',moby),('Shelley',shelley),('Holmes',holmes),('Alice',external),('Pride',pride),('Shakespeare',lambda:test)]:
        x,y=fn()
        print(title,len(y),flush=True)
        for n in ('kron','dense'):
            k=inputs(x,n)
            for tag in ['fp32','v5']+tags:
                rows=[]
                for i in range(5):
                    if tag=='fp32':
                        w=t.from_numpy(weights(model(n,i))).reshape(640,64)
                        size=163840
                    elif tag=='v5':
                        blob=(folder/f'{n}{i}-8.tuned').read_bytes()
                        w=decode5(blob)
                        size=len(blob)
                    else:
                        blob=(dest/f'{n}{i}-{tag}.opt').read_bytes()
                        w=decode6(blob)
                        size=len(blob)
                    r=measure(k,y,w,n)
                    rows.append(r)
                    out.writerow([title,n,tag,i,size,*r])
                print(n,tag,*np.mean(rows,0),flush=True)
                f.flush()
