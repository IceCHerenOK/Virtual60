import csv,statistics
rows=[]
for file in ['scores','strict']:
    rows+=list(csv.DictReader(open('v14/'+file+'.csv')))
assert len(rows)==126
for key in sorted({(x['model'],x['passes']) for x in rows}):
    print(*key,end=' ')
    for corpus in ('shakespeare','middlemarch'):
        r=[x for x in rows if (x['model'],x['passes'])==key and x['corpus']==corpus]
        assert len(r)==3
        print(*[round(statistics.mean(float(x[c] or 0) for x in r),5) for c in ('acc','bpc','depth','fixed','broken')],end=' ')
    print()
