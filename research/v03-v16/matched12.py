import transformer12 as tr
from transformer12 import *
# Dense-equivalent causal attention accounting. Excludes softmax, top-k and memory traffic.
def mac(kind):
    h=192 if kind in ('wide','gen') else 128
    return 3*(4*64**2+2*64*h+2*64*L)+64**2+(3*2*192*64**2//(B*L) if kind in ('gen','route') else 0)
if __name__=='__main__':
    tr.out=Path('v12/matched')
    tr.out.mkdir(exist_ok=True)
    data,dev,test,novel=[v.cuda() for v in (a[:900000],a[900000:1000000],a[1000000:],external())]
    with (tr.out/'scores.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['kind','seed','steps','mac','checkpoint','val_bpc','seconds','train_peak','test_bpc','test_acc','novel_bpc','novel_acc'])
        for seed in range(3):
            idx=batches(seed)
            for kind in kinds:
                steps=round(N*mac('dense')/mac(kind))
                metrics=fit(kind,seed,data,dev,idx,steps)
                m=read(kind,seed)
                assert abs(score(m,dev)[0]-metrics[1])<.0001
                row=[kind,seed,steps,steps*B*L*mac(kind),*metrics,*score(m,test),*score(m,novel)]
                print(*row,flush=True)
                writer.writerow(row)
                f.flush()
                del m
