"""Check every compressed checkpoint against its explicit FP32 decoding."""
from precision23 import *
import native23,packed23

@t.inference_mode()
def main(folder):
    t.set_num_threads(2)
    stats=json.loads((folder/'precision.json').read_bytes())
    data=prepare()
    rng=t.Generator(device='cuda').manual_seed(2301)
    checks=[]
    original={}
    for seed in range(5):
        blob,_=checkpoint('kron',seed,folder.name)
        p=t.from_numpy(np.frombuffer(blob,'<f4').copy()).cuda()
        original[seed]={name:evaluate(lambda a:native23.logits(a.to(t.uint8),p,'kron'),x,y)
                        for name,(x,y,_) in data.items()}
    ids=t.randint(64,(8192,9),device='cuda',dtype=t.uint8,generator=rng)
    ids[0]=0
    ids[1]=63
    for k in MODES:
        for seed in range(5):
            desc=stats['details'][k][seed]
            blob=(folder/'packed'/f'kron_{seed}.{k}').read_bytes()
            assert hashlib.sha256(blob).hexdigest()==desc['sha']
            raw=decode(blob,k)
            packed=packed23.predictor(blob,k)
            explicit=t.from_numpy(np.frombuffer(raw,'<f4').copy()).cuda()
            ref=native23.logits(ids,explicit,'kron')
            got=packed(ids)
            t.testing.assert_close(got,ref,rtol=2e-5,atol=.00005)
            max_err=float((ref-got).abs().max())
            gold=load('kron',raw).double()(ids[:512].cpu().long())
            t.testing.assert_close(gold,got[:512].cpu().double(),rtol=1.e-4,atol=.0002)
            rec=dict(mode=k,seed=seed,bytes=len(blob),sha=desc['sha'],max_abs=max_err,
                     max_cpu_error=float((gold-got[:512].cpu().double()).abs().max()),books={})
            if seed==0:
                # Identity under replay, boundary checks, and invalid input handling.
                assert packed(ids[:0]).shape==(0,64)
                bad=ids[:1].clone()
                bad[:,3]=64
                assert packed(bad).isnan().all()
                try:decode(blob[:-2],k)
                except ValueError:pass
                else:raise AssertionError('truncated file was accepted')
                if k=='group8':
                    corrupt=bytearray(blob)
                    corrupt[2048]=255
                    assert packed23.predictor(corrupt,k)(ids[:1]).isnan().all()
            for name,(x,y,_) in data.items():
                (bpc,acc),ref_pred=original[seed][name]
                res,_=evaluate(lambda a:packed(a.to(t.uint8)),x,y,ref_pred)
                ref_metrics=desc['metrics'][name]
                diff=[res[0]-ref_metrics['bpc'],res[1]-ref_metrics['acc']]
                rec['books'][name]=dict(bpc=res[0],acc=res[1],delta=diff,changed_pct=res[2],
                                        delta_bpc=res[0]-bpc,delta_acc=res[1]-acc)
                assert abs(diff[0])<0.0002,(k,seed,name,diff)
            checks.append(rec)
            print(k,seed,max_err,rec['max_cpu_error'],flush=True)
    (folder/'verified_packed.json').write_text(json.dumps(checks,indent=2,allow_nan=False))
if __name__=='__main__':main(OUT/sys.argv[1])
