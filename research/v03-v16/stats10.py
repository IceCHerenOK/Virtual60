import math
from pathlib import Path
texts=['cities','moby','frankenstein','pride','holmes']
data={}
for log,label in [('v8/base','original'),('v9/eval','v9'),('v10/eval',None)]:
    mode=label
    for line in Path(log+'.log').read_text().splitlines():
        if not label and line in ('original','v9','full','layers','book'):mode=line
        if not line:continue
        row=line.split()
        if row[0] in texts+['wells']:
            data.setdefault(mode,{})[row[0]]=(int(row[1]),float(row[2]))
for name in ['original','v9','full','layers','book']:
    d=data[name]
    assert set(d)==set(texts+['wells'])
    correct=sum(d[key][0] for key in texts)
    nll=sum(d[key][1] for key in texts)/5
    print(name,'5 texts',correct,round(correct/51.2,4),round(math.exp(nll),3),'Wells',d['wells'][0],round(d['wells'][0]/20.48,4),round(math.exp(d['wells'][1]),3))
