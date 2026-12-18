import math
from pathlib import Path
for name in ['v8/base','v8/eval','v9/isolate','v9/eval','v9/tableeval']:
    rows=[r.split() for r in Path(name+'.log').read_text().splitlines() if r.startswith(('cities ','moby ','frankenstein ','pride ','holmes ','treasure '))]
    while rows:
        count=1 if rows[0][0]=='treasure' else 5
        a,rows=rows[:count],rows[count:]
        print(name,a[0][0],round(100*sum(int(r[1]) for r in a)/(2048 if count==1 else 5120),4),round(math.exp(sum(float(r[2]) for r in a)/count),3))
