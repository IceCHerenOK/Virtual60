"""Recompute the aggregate of each trained State with an expanded chain on CPU."""
import json, time, hashlib
from pathlib import Path
import numpy as np
import state22, chain22
from test_state22 import homogeneous

def main(folder):
    p=state22.parse(state22.emit(64))
    q=chain22.parse(chain22.emit((1,)+(65,)*9+(1,)))
    rows=[]
    for seed in range(5):
        path=folder/f'state_{seed}.bin'
        raw=path.read_bytes()
        sha=hashlib.sha256(raw).hexdigest()
        assert sha==json.loads(path.with_suffix('.json').read_bytes())['sha']
        flat=np.frombuffer(raw,'<f4')
        cores=homogeneous(flat,64)
        expected=q.inner(cores,cores)
        got=p.inner(flat,flat)
        np.testing.assert_allclose(got,expected,rtol=1e-12)
        rt=[]
        for i in range(110):
            start=time.perf_counter_ns()
            p.inner(flat,flat)
            if i>=10:rt.append((time.perf_counter_ns()-start)/1000)
        row=dict(seed=seed,sha=sha,entries=2**60,physical=flat.nbytes,
                 expanded_core_numbers=sum(c.size for c in cores),squared_norm=got,
                 tt_squared_norm=expected,relative_error=abs(got-expected)/expected,
                 rms=float(np.sqrt(got/2**60)),cpu_median_us=float(np.median(rt)),
                 cpu_p95_us=float(np.percentile(rt,95)))
        rows.append(row)
        print(seed,row['rms'],row['relative_error'],row['cpu_median_us'])
    (folder/'aggregate.json').write_text(json.dumps(rows,indent=2,allow_nan=False))

if __name__=='__main__':main(Path(__file__).parent/'v22/main')
