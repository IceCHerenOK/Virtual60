import csv,statistics,math
from pathlib import Path
r=list(csv.DictReader(open('v7/results.csv')))
assert len(r)==280
for n in ('kron','dense'):
    for tag in ('fp32','v6','20480','10240'):
        sub=[x for x in r if x['model']==n and x['version']==tag]
        print(n,tag,*[statistics.mean(float(x[k]) for x in sub) for k in ('acc','bpc')])
for name in ['qwen7','affine7']:
    lines=[x.split() for x in Path(name+'.log').read_text().splitlines() if ' top1 ' in x]
    for b in sorted(set(x[0] for x in lines)):
        sub=[x for x in lines if x[0]==b]
        print(name,b,len(sub),statistics.mean(float(x[-1]) for x in sub),math.exp(statistics.mean(float(x[3]) for x in sub)))
