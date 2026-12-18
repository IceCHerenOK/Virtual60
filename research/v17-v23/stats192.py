import json,sqlite3,hashlib
from pathlib import Path
import numpy as np
p=Path('v192')
def load(f):return json.loads((p/f).read_bytes())
for file,h in load('hashes.json').items():
    assert hashlib.sha256(Path(file).read_bytes()).hexdigest()==h
test=load('test.json')
assert len(test)==len(set(r['q'] for r in test))==400
db=sqlite3.connect('file:v192/one.sqlite?mode=ro',uri=True)
valid=dict(db.execute('select question,answer from facts where conflict is null'))
assert len(valid)==100 and db.execute('select count(*) from facts where conflict is not null').fetchone()[0]==25
assert set(valid.values())=={r['target'] for r in test if r['target']}
db.close()
rng=np.random.default_rng(192)
groups={k:sorted({r['pair'] for r in test if r['kind']==k}) for k in ('absent','conflict','deleted')}
assert [len(x) for x in groups.values()]==[50,25,25]
boot=np.concatenate([rng.choice(ids,(10000,len(ids))) for ids in groups.values()],1)
def ci(counts):return np.round(np.percentile(counts[boot].sum(1)/2,[2.5,97.5]),3).tolist()
def counts(rows,predicate):
    return np.bincount([r['pair'] for r in rows if predicate(r)],minlength=100)
summary={}
for mode in ('none','one','two','guard'):
    mem=load(mode+'.mem')
    assert mem['code']==0 and mem['peak'][1]>0
    data=load(mode+'.json')
    rows=data['rows']
    assert len(rows)==len(test)
    for r,item in zip(rows,test):
        assert all(r[k]==v for k,v in item.items())
        if r['match']:assert valid[r['match'][0]]==r['match'][1]
        assert r['answer']==(r['raw'] if mode=='none' or r['match'] else '')
    yes=[r for r in rows if r['target']]
    no=[r for r in rows if not r['target']]
    assert len(yes)==len(no)==200
    hits=counts(yes,lambda r:r['answer']==r['target'])
    false=counts(no,lambda r:bool(r['answer']))
    p95=float(np.percentile([r['ms'] for r in rows],95))
    if mode=='none':ref=p95
    if mode=='one':fh,ff=hits,false
    result=dict(hits=int(hits.sum()),ci=ci(hits),false=int(false.sum()),false_ci=ci(false),
        new=sum(r['form']=='new' and r['answer']==r['target'] for r in yes),
        wrong=sum(bool(r['answer']) and r['answer']!=r['target'] for r in yes),
        source_ok=sum(bool(r['match']) and r['match'][1]==r['target'] for r in yes),
        copy_errors=sum(bool(r['match']) and r['match'][1]!=r['raw'] for r in rows),
        unknown={k:sum(bool(r['answer']) and r['kind']==k for r in no) for k in groups},
        p95_ms=round(p95,3),search_p95=round(float(np.percentile([r['search'] for r in rows],95)),3),
        cpu=round(data['cpu'],3),peak=mem['peak'],pass_all=bool(hits.sum()>=160 and false.sum()<=10 and p95<=ref*1.2 and mem['peak'][1]<2e9))
    if mode in ('two','guard'):
        result.update(hit_delta_ci=ci(hits-fh),false_delta_ci=ci(false-ff))
    if mode=='two':th,tf=hits,false
    if mode=='guard':result.update(guard_hit_delta_ci=ci(hits-th),guard_false_delta_ci=ci(false-tf))
    summary[mode]=result
    print(mode,result)
(p/'summary.json').write_text(json.dumps(summary,indent=2))
def transitions(before,after):
    a=load(before+'.json')['rows']
    b=load(after+'.json')['rows']
    changes=[]
    def label(r):
        if not r['answer']:return 'refused'
        if not r['target']:return 'false'
        return 'correct' if r['answer']==r['target'] else 'wrong'
    for old,new in zip(a,b,strict=True):
        assert old['q']==new['q']
        if label(old)!=label(new):
            changes.append(dict(q=new['q'],kind=new['kind'],form=new['form'],before=label(old),after=label(new),old=old['match'],new=new['match']))
    return changes
from collections import Counter
changes={}
for before,after in [('one','two'),('two','guard')]:
    key=before+'-'+after
    changes[key]=transitions(before,after)
    print(key,Counter((x['before'],x['after']) for x in changes[key]))
(p/'changes.json').write_text(json.dumps(changes,ensure_ascii=False,indent=1),encoding='utf8')
