"""Validate arithmetic, addressing, stable inference, and exact contractions."""
from runtime22 import *
import itertools
def cpu_structured(kind,raw):
    m=Virtual(kind,raw)
    rng=np.random.default_rng(2022)
    sub=list(itertools.product(*[rng.choice(64,2,replace=False) for _ in range(9)]))
    rows=np.asarray(sub)
    probs=np.zeros((9,64))
    for j in range(9):probs[j,np.unique(rows[:,j])]=.5
    error=float(np.abs(m.mix(probs)-np.mean([m.logits(x) for x in rows],axis=0)).max())
    assert error<1e-8
    for pos in (0,1,(1<<54)-1,1<<54,(1<<60)-2,(1<<60)-1,*rng.integers(0,1<<60,size=64).tolist()):
        chars=pieces(pos)
        assert address_for(''.join(ALPHABET[i] for i in chars))==pos
        assert abs(m.at(pos)-m.logits(chars[:-1])[chars[-1]])<1e-9
    return dict(boundaries=[m.at(0),m.at((1<<60)-1)],mixture_max_abs=error,
                rms=m.rms(),mean_logits=float(m.mix(np.full((9,64),1/64)).mean()))
@t.inference_mode()
def verify(folder):
    results=[]
    rng=np.random.default_rng(22)
    # A full row represents 64 entries. Each random context fits exactly in 54 bits.
    random_ids=rng.integers(0,64,(65536,9),dtype=np.int64)
    random_ids[:2]=np.array([[0]*9,[63]*9])
    contexts=t.tensor(random_ids,device='cuda')
    val=t.tensor(np.array([ALPHABET.index(c) for c in TEXT[900000:910000]]),device='cuda').unfold(0,9,1).contiguous()
    for path in sorted(folder.glob('*.bin')):
        kind=path.stem.split('_')[0]
        raw=path.read_bytes()
        assert hashlib.sha256(raw).hexdigest()==json.loads(path.with_suffix('.json').read_bytes())['sha']
        fn=predictor(kind,raw)
        ref=load(kind,raw,'cuda')
        ids=t.cat([val,contexts[:1024]],0)
        got=fn(ids)
        exp=ref(ids)
        diff=(got-exp).abs()
        t.testing.assert_close(got,exp,atol=.001,rtol=.0002,msg=lambda s:f'{path.name}: {s}')
        row=dict(name=path.stem,bytes=len(raw),max_abs=diff.max().item(),argmax_disagreements=int((got.argmax(-1)!=exp.argmax(-1)).sum()))
        if kind in ('chain','state'):
            row.update(cpu_structured(kind,raw))
            y=t.cat([fn(batch) for batch in contexts.split(8192)]).double()
            rms=float(y.square().mean().sqrt())
            row.update(sampled_rms=rms,sampled_mean=float(y.mean()))
            virt=Virtual(kind,raw)
            expected=np.stack([virt.logits(x) for x in random_ids[:128]])
            obs=y[:128].cpu().numpy()
            np.testing.assert_allclose(obs,expected,atol=.001,rtol=.0002)
            row['gpu_vs_fp64']=float(np.max(np.abs(obs-expected)))
        print(row,flush=True)
        results.append(row)
    assert len(results)==30
    (folder/'verified.json').write_text(json.dumps(results,indent=2,allow_nan=False))
if __name__=='__main__':
    t.set_num_threads(2)
    verify(OUT/sys.argv[1])
