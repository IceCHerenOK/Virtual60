from pathlib import Path
import math,csv,statistics
rows=list(csv.DictReader(open('v11/tiny.csv')))
assert len(rows)==15
for k in ('dense64','gen','dense128'):
    data=[r for r in rows if r['kind']==k]
    print(k,data[0]['bytes'],[(col,round(statistics.mean(float(r[col]) for r in data),6),round(statistics.stdev(float(r[col]) for r in data),6)) for col in ('shakespeare_acc','worlds_acc','shakespeare_bpc','worlds_bpc')])
for mode in ['v11','direct']:
    s=Path('v11/eval.log').read_text().split('\n'+mode+'\n')[1].split('peak allocated')[0]
    q=[line.split() for line in s.splitlines() if line.startswith(('cities ','moby ','frankenstein ','pride ','holmes '))]
    assert len(q)==5
    print(mode,sum(int(r[1]) for r in q)/51.2,math.exp(sum(float(r[2]) for r in q)/5))
