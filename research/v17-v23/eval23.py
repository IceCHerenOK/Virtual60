"""Paired V23 comparison plus two interventions on the frozen Kron checkpoints."""
from model23 import *
import sys

def prepare():
    keys=np.unique(address(make_train()[0][0]).numpy())
    datasets={}
    for name in (*BOOKS,'shakespeare'):
        x,y=windows(external(name))
        idx=address(x).numpy()
        unseen=~np.isin(idx,keys,kind='sort')
        assert unseen.any()
        print(name,len(y),'unseen',int(unseen.sum()),flush=True)
        datasets[name]=(x.cuda(),y.cuda(),t.from_numpy(unseen).cuda())
    return datasets

@t.inference_mode()
def run(folder):
    t.set_num_threads(3)
    checked=json.loads((folder/'verified.json').read_bytes())
    signatures={(r['kind'],r['seed']):r['sha'] for r in checked}
    assert len(signatures)==25
    data=prepare()
    outdir=folder/'eval'
    outdir.mkdir(exist_ok=True)
    for k in (*NAMES,'gru','drop','remove_cross'):
        for seed in range(5):
            source='kron' if k in ('drop','remove_cross') else k
            raw,meta=checkpoint(source,seed,folder.name)
            assert signatures[source,seed]==meta['sha']
            m=load(source,raw,'cuda',native=True)
            if k=='drop':m.kind='identity'
            elif k=='remove_cross':m.kind='diag'
            rec=dict(sha=meta['sha'],source=source,mode=k,seed=seed,books={})
            for name,(x,y,unseen) in data.items():
                res,stats=score(m,(x,y),detail=True)
                novel=stats[unseen].double().mean(0).tolist()
                rec['books'][name]=dict(n=len(y),unseen=int(unseen.sum()),metrics=res,new_metrics=novel)
            (outdir/f'{k}_{seed}.json').write_text(json.dumps(rec,indent=2,allow_nan=False))
            print(k,seed,round(np.mean([rec['books'][b]['metrics'][0] for b in BOOKS]),5),flush=True)

if __name__=='__main__':run(OUT/sys.argv[1])
