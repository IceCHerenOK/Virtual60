import csv,statistics
rows=list(csv.DictReader(open('v15/scores.csv')))
assert len(rows)==72
for name in ['study','middlemarch','shakespeare']:
    for k in ['fixed2','fixed4','fixed8','stop','critic','confidence','dense']:
        group=[r for r in rows if r['corpus']==name and r['mode']==k]
        assert len(group)==3
        print(name,k,*[round(statistics.mean(float(r[c]) for r in group),6) for c in ('acc','bpc','depth','rollback','brier','fixed','broken')])
