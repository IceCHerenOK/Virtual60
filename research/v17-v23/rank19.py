from index19 import *
enc=Retriever()
gates=read('gates.json')
for split in ['cal','test']:
    ix=Index(split,enc)
    report={}
    for mode in modes[1:]:
        data=[]
        a,b=gates[mode]
        for case in read(split+'.json'):
            row,s,g=ix.best(case['q'],mode)
            reason='conflict' if row[4] else 'score' if s<a else 'margin' if g<b else 'accepted'
            data.append(dict(q=case['q'],target=case['target'],candidate=row[0],code=row[1],score=s,margin=g,reason=reason))
        yes=[r for r in data if r['target']]
        print(split,mode,'top1',sum(r['target']==r['code'] for r in yes),'correct but withheld',sum(r['target']==r['code'] and r['reason']!='accepted' for r in yes),'unknown accepted',sum(not r['target'] and r['reason']=='accepted' for r in data),flush=True)
        report[mode]=data
    save(split+'-rank.json',report)
