import csv,statistics
rows=list(csv.DictReader(open('v6/results.csv')))
assert len(rows)==480
for n in ('kron','dense'):
    for title in ['Moby','Shelley','Holmes','Alice','Pride','Shakespeare','ALL']:
        sub=[r for r in rows if r['model']==n and title in (r['text'],'ALL')]
        a=[100*statistics.mean(float(r['acc']) for r in sub if r['version']==v) for v in ['fp32','v5','4-0','4-1','8-0','8-1','16-0','16-1']]
        print(n,title,*[round(x,4) for x in a],round(a[0]-a[5],4))
