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
def cities():
    raw=Path('cities.txt').read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='d54c2b80d40a40b982cd88852c6180bb944d95acdb028af3d0e01a1750681784'
    body=raw.decode('utf8').split('*** START OF')[1].split('***',1)[1].split('*** END OF')[0]
    body=body.translate({8216:39,8217:39,8220:34,8221:34,8212:45})
    body=re.sub(r'\s+',' ',body)
    return windows(t.tensor([alphabet.index(c) for c in body if c in alphabet]))
from group7 import *
with (dest/'results.csv').open('w',newline='') as f:
    out=csv.writer(f)
    out.writerow(['text','model','version','seed','bytes','bpc','acc'])
    for title,fn in [('Cities',cities),('Moby',moby),('Shelley',shelley),('Holmes',holmes),('Alice',external),('Pride',pride),('Shakespeare',lambda:test)]:
        x,y=fn()
        for n in ('kron','dense'):
            k=inputs(x,n)
            for tag in ['fp32','v6',20480,10240]:
                rows=[]
                for i in range(5):
                    if tag=='fp32':
                        w=t.from_numpy(weights(model(n,i))).reshape(640,64)
                        size=163840
                    else:
                        blob=(b'V7GS'+Path(f'v6/{n}{i}.best').read_bytes()[4:]) if tag=='v6' else (dest/f'{n}{i}-{tag}.gs').read_bytes()
                        w=decode7(blob)
                        size=len(blob)
                    r=measure(k,y,w,n)
                    rows.append(r)
                    out.writerow([title,n,tag,i,size,*r])
                print(title,len(y),n,tag,*np.mean(rows,0),flush=True)
                f.flush()
