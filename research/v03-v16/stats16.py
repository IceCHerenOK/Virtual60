import csv,statistics
rows=list(csv.DictReader(open('v16/scores.csv')))
assert len(rows)==117
for corpus in ('sense','shakespeare','middlemarch'):
    for kb in ('0','4','16','64'):
        for mode,kind in [('baseline','none'),('frozen','errors'),('online','errors'),('empty','errors'),('online','all')]:
            group=[r for r in rows if (r['corpus'],r['KiB'],r['mode'],r['kind'])==(corpus,kb,mode,kind)]
            if not group:continue
            assert len(group)==3
            print(corpus,kb,mode,kind,*[round(statistics.mean(float(r[c]) for r in group),6) for c in ('accuracy','bpc','hit','fixed','broken')])
