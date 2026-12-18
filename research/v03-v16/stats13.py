import csv,statistics
rows=list(csv.DictReader(open('v13/scores.csv')))
assert len(rows)==66
for k in ('dense','single','1','2','3','5','10','20','50','100','adaptive'):
    print(k,end=' ')
    for corpus in ('shakespeare','jane'):
        group=[r for r in rows if r['corpus']==corpus and r['model']==k]
        assert len(group)==3
        print(*[round(statistics.mean(float(r[c]) for r in group),6) for c in ('acc','bpc','depth')],end=' ')
    print()
