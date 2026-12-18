import json,numpy as np,sqlite3
from pathlib import Path
p=Path('v19')
def read(f):return json.loads((p/f).read_bytes())
tests=read('test.json')
assert len(tests)==len({r['q'] for r in tests})==400
db=sqlite3.connect('file:v19/test.sqlite?mode=ro',uri=True)
valid=dict(db.execute('select question,answer from facts where conflict is null'))
assert len(valid)==100 and db.execute('select count(*) from facts where conflict is not null').fetchone()[0]==25
db.close()
assert set(valid.values())=={r['target'] for r in tests if r['target']}
out={}
rng=np.random.default_rng(190)
# Pair-cluster bootstrap, preserving the proportions of the three negative groups.
ids=np.concatenate([rng.choice([i for i in range(100) if i%4 in group],(10000,len(group)*25)) for group in [(0,2),(1,),(3,)]],axis=1)
def ci(sub,hit):
    counts=np.bincount([r['pair'] for r in sub if hit(r)],minlength=100)
    return np.percentile(counts[ids].sum(1)/2,[2.5,97.5]).tolist()
def correct(r):return r['answer']==r['target']
def issued(r):return bool(r['answer'])
def retrieved(r):return bool(r['match']) and r['match'][1]==r['target']
for mode in ['none','text','mini','hybrid']:
    m=read(mode+'.mem')
    assert m['code']==0 and m['peak'][1]>0
    data=read(mode+'.json')
    rows=data['rows']
    assert len(rows)==400
    for r,item in zip(rows,tests):
        assert all(r[k]==v for k,v in item.items())
        if r['match']:assert valid[r['match'][0]]==r['match'][1]
        assert r['answer']==(r['raw'] if mode=='none' or r['match'] else '')
    yes=[r for r in rows if r['target']]
    no=[r for r in rows if not r['target']]
    assert len(yes)==len(no)==200
    p95=float(np.percentile([r['ms'] for r in rows],95))
    if mode=='none':ref=p95
    hits=sum(map(correct,yes))
    false=sum(map(issued,no))
    result=dict(hits=hits,ci=ci(yes,correct),false=false,false_ci=ci(no,issued),retrieved=sum(map(retrieved,yes)),wrong=sum(issued(r) and not correct(r) for r in yes),alias=sum(correct(r) and r['form']=='alias' for r in yes),unknown={k:sum(issued(r) and r['kind']==k for r in no) for k in ['absent','conflict','deleted']},p95_ms=round(p95,3),search_p95=round(float(np.percentile([r['search'] for r in rows],95)),3),cpu=round(data['cpu'],3),peak=m['peak'],pass_all=hits>=160 and false<=10 and p95<=ref*1.2 and m['peak'][1]<2e9)
    print(mode,result)
    out[mode]=result
(p/'summary.json').write_text(json.dumps(out,indent=2))
for mode in ['text','mini','hybrid']:
    rows=read(mode+'.json')['rows']
    rank=read('test-rank.json')[mode]
    assert len(rank)==len(rows)
    errors=[]
    for r,s in zip(rows,rank):
        assert r['q']==s['q']
        assert r['match']==([s['candidate'],s['code']] if s['reason']=='accepted' else None)
        if r['match'] and r['match'][1]!=r['raw']:errors.append(r['q'])
    print('verified',mode,len(rows),'copy errors',len(errors))
if (p/'sleep.json').exists():
    a=read('mini.json')
    b=read('sleep.json')
    mem=read('sleep.mem')
    assert mem['code']==0 and len(b['rows'])==400
    for x,y in zip(a['rows'],b['rows']):
        assert all(x[k]==y[k] for k in ('q','match','answer','raw'))
    extra=dict(cpu=b['cpu'],peak=mem['peak'],p95=float(np.percentile([r['ms'] for r in b['rows']],95)),search=float(np.percentile([r['search'] for r in b['rows']],95)),identical=400)
    print('sleep',extra)
    (p/'cpu.json').write_text(json.dumps(extra,indent=2))
