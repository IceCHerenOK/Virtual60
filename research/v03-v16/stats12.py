import csv,statistics
from pathlib import Path
for name in ['scores.csv','matched/scores.csv']:
    p=Path('v12')/name
    rows=list(csv.DictReader(p.open()))
    print(name,len(rows))
    for k in ['dense','gen','route','wide']:
        group=[r for r in rows if r['kind']==k]
        if len(group)!=3:continue
        def avg(col):return statistics.mean(float(r[col]) for r in group)
        print(k,group[0].get('steps',600),group[0].get('mac',''),*[round(avg(j),6) for j in ('test_acc','novel_acc','test_bpc','novel_bpc','seconds','train_peak')])
