import json,hashlib
import numpy as np
from pathlib import Path
p=Path('v18')
def read(f):return json.loads((p/f).read_bytes())
tasks=read('tasks.json')
labels=np.array([r['label'] for r in tasks])
assert len(tasks)==400 and len(set(r['p'] for r in tasks))==400
rng=np.random.default_rng(180)
# Resample parallel RU/EN questions together, within each category.
indices=np.concatenate([rng.integers(i,i+50,(10000,50)) for i in range(0,200,50)],axis=1)
assert all((a['group'],a['i'])==(b['group'],b['i']) for a,b in zip(tasks[:200],tasks[200:]))
results={}
for name in ['base','base4','v10','large4','large']:
    row={}
    if (p/(name+'.mem')).exists():
        mem=read(name+'.mem')
        assert mem['code']==0
        rss,ded,shared=mem['peak']
        bench=read(name+'.json')
        assert bench['reps']==30 and len(bench['interval_ms'])==3810 and len(bench['tokens'])==128
        assert ded>0
        row.update(rss=rss,dedicated=ded,shared=shared,p95=bench['p95'],ttft=bench['ttft'],cpu=bench['cpu_pct'],tps=1000/np.mean(bench['interval_ms']),passed=bool(ded<2e9 and bench['p95']<=1.2*read('base.json')['p95']))
    if (p/(name+'.eval.json')).exists():
        e=read(name+'.eval.json')
        for k,f in [('tasks','tasks.json'),('novel','novel.txt')]:
            assert e[k]==hashlib.sha256((p/f).read_bytes()).hexdigest()
        pred=np.argmax(e['scores'],axis=1)
        hits=(pred==labels).astype(int)
        assert hits.sum()==e['correct']
        if name=='base':ref=hits
        delta=(hits-ref).reshape(2,200).mean(axis=0)*100
        row.update(ppl=e['ppl'],correct=e['correct'],languages=hits.reshape(2,200).sum(1).tolist(),categories=hits.reshape(2,4,50).sum((0,2)).tolist(),choices=np.bincount(pred,minlength=4).tolist(),delta_pp=delta.mean(),ci=np.percentile(delta[indices].mean(1),[2.5,97.5]).tolist())
    print(name,row)
    results[name]=row
(p/'summary.json').write_text(json.dumps(results,indent=2))
