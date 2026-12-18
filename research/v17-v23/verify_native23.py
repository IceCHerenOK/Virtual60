"""Re-evaluate GPU predictions from a single native CUDA launch per window batch."""
from model23 import *
from eval23 import prepare
from native23 import logits
import sys

@t.inference_mode()
def run(folder):
    t.set_num_threads(2)
    data=prepare()
    rng=t.Generator(device='cuda').manual_seed(23)
    x=t.randint(64,(8192,9),device='cuda',generator=rng,dtype=t.uint8)
    x[:2]=t.tensor([[0]*9,[63]*9],device='cuda',dtype=t.uint8)
    rows=[]
    for kind in ('kron','diag','gru'):
        for seed in range(5):
            raw,meta=checkpoint(kind,seed,folder.name)
            base=json.loads((folder/'eval'/f'{kind}_{seed}.json').read_bytes())
            assert meta['sha']==base['sha']
            m=load(kind,raw,'cuda',native=True)
            w=t.from_numpy(np.frombuffer(raw,'<f4').copy()).cuda()
            def fn(ids):return logits(ids.to(t.uint8),w,kind)
            expected=load(kind,raw).double()(x.cpu().long())
            got=fn(x)
            t.testing.assert_close(got.double().cpu(),expected,rtol=1.e-4,atol=.0002)
            record=dict(kind=kind,seed=seed,sha=meta['sha'],max_abs=(got.double().cpu()-expected).abs().max().item(),books={})
            # Compare exactly the same raw input with both cuDNN math modes.
            previous=t.backends.cudnn.allow_tf32
            try:
                for flag in (True,False):
                    t.backends.cudnn.allow_tf32=flag
                    ref=m(x.long())
                    record['tf32_'+str(flag)]=dict(max_native_delta=float((got-ref).abs().max()),
                        max_cpu_delta=float((ref.double().cpu()-expected).abs().max()),
                        argmax_diff=int((got.argmax(-1)!=ref.argmax(-1)).sum()))
            finally:t.backends.cudnn.allow_tf32=previous
            for name,(ids,y,_) in data.items():
                res=score(fn,(ids,y))
                ref=base['books'][name]['metrics']
                diff=np.array(res)-ref
                record['books'][name]=dict(metrics=res,delta=diff.tolist())
                # Large corpus top-1 scores can differ near ties. Keep the primary
                # benchmark unchanged and independently verify every CPU comparison.
                assert abs(diff[0])<.0002 and abs(diff[1])<.0002,(kind,seed,name,diff)
            rows.append(record)
            print(kind,seed,record['max_abs'],max(abs(r['delta'][0]) for r in record['books'].values()),flush=True)
    (folder/'verified_native.json').write_text(json.dumps(rows,indent=2,allow_nan=False))
if __name__=='__main__':run(OUT/sys.argv[1])
