from qat import *
import csv
def holmes():
    raw=Path('holmes.txt').read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='922e2a12ccb43a4c9544c260b2166c6ad2097aeb5957faeee113f173bb857cd0'
    body=raw.decode('utf8').split('*** START OF')[1].split('***',1)[1].split('*** END OF')[0]
    body=body.translate({8216:39,8217:39,8220:34,8221:34,8212:45})
    body=re.sub(r'\s+',' ',body)
    return windows(t.tensor([alphabet.index(c) for c in body if c in alphabet]))
def run(n):
    with (root/f'{n}.csv').open('w',newline='') as f:
        out=csv.writer(f)
        out.writerow(['corpus','model','version','seed','bytes','bpc','acc'])
        for title,(x,y) in [('Holmes',holmes()),('Alice',external()),('Pride',pride()),('Shakespeare',test)]:
            k=inputs(x,n)
            for tag,bits in [('fp32',32),('v3',4),('v4',4)]:
                rows=[]
                for i in range(5):
                    p=root/f'{n}{i}.bin' if tag=='v4' else Path(f'v3/{n}{i}-{bits}.bin')
                    raw=p.read_bytes()
                    w=t.from_numpy(decode(raw,bits)).reshape(640,64)
                    r=measure(k,y,w,n)
                    rows.append(r)
                    out.writerow([title,n,tag,i,len(raw),*r])
                print(title,len(y),n,tag,np.mean(rows,0),flush=True)
if __name__=='__main__':
    import sys
    for n in sys.argv[1:] or ['kron','dense']:run(n)
