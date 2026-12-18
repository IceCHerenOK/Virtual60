"""Frozen V23 files to smaller representations with measured numerical drift."""
from model23 import *
from eval23 import prepare
from verify23 import verify_training
import sys
S=40736
MODES=('fp16','q8','q4','group8')
SIZES_PACKED=dict(fp16=S*2,q8=S+2*(S//32),q4=S//2+2*(S//32),group8=38176*2+128*8*2+320)

def book128(v):
    # Deterministic farthest-point seeding followed by Euclidean Lloyd updates.
    x=v.reshape(320,8).astype('d')
    centers=np.empty((128,8))
    dist=np.full(len(x),np.inf)
    ix=0
    for i in range(len(centers)):
        centers[i]=x[ix]
        dist=np.minimum(dist,((x-x[ix])**2).sum(1))
        ix=int(dist.argmax())
    for i in range(25):
        labels=((x[:,None]-centers[None])**2).sum(2).argmin(1)
        if i and np.array_equal(labels,last):break
        last=labels.copy()
        for k in np.unique(labels):
            centers[k]=x[labels==k].mean(0)
    centers=centers.astype('<f2')
    codes=((x[:,None]-centers[None])**2).sum(2).argmin(1).astype('u1')
    return centers.tobytes()+codes.tobytes()

def pack(raw,k):
    x=np.frombuffer(raw,'<f4')
    assert x.shape==(S,) and np.isfinite(x).all()
    if k=='fp16':out=x.astype('<f2').tobytes()
    elif k=='group8':
        residual=x[:2560].reshape(40,8,8)-np.eye(8)
        out=book128(residual)+x[2560:].astype('<f2').tobytes()
    elif k in ('q4','q8'):
        q=127 if k=='q8' else 7
        a=x.reshape(-1,32)
        scale=(np.abs(a).max(1)/q).astype('<f2')
        scale[scale==0]=1
        z=np.rint(a/scale[:,None].astype('f')).clip(-q,q).astype('i1').reshape(-1)
        if k=='q4':
            z=(z+8).astype('u1')
            z=(z[::2]|(z[1::2]<<4))
        out=scale.tobytes()+z.tobytes()
    else:raise ValueError(k)
    assert len(out)==SIZES_PACKED[k]
    return out

def decode(blob,k):
    if len(blob)!=SIZES_PACKED[k]:raise ValueError('bad packed length')
    if k=='fp16':y=np.frombuffer(blob,'<f2').astype('f')
    elif k=='group8':
        centers=np.frombuffer(blob[:2048],'<f2').reshape(128,8).astype('f')
        codes=np.frombuffer(blob[2048:2368],'u1')
        if codes.max()>=128:raise ValueError('bad code')
        y=np.concatenate([(centers[codes].reshape(40,8,8)+np.eye(8,dtype='f')).ravel(),
                          np.frombuffer(blob[2368:],'<f2').astype('f')])
    else:
        pos=2*(S//32)
        scale=np.frombuffer(blob[:pos],'<f2').astype('f')
        if not (scale>0).all():raise ValueError('invalid scale')
        if k=='q4':
            z=np.frombuffer(blob[pos:],'u1')
            z=np.stack([z&15,z>>4],1).astype('i1')-8
        else:z=np.frombuffer(blob[pos:],'i1')
        y=(z.reshape(-1,32)*scale[:,None]).ravel()
    assert y.size==S and np.isfinite(y).all()
    return y.astype('<f4').tobytes()

@t.inference_mode()
def evaluate(model,ids,targets,ref=None):
    rows=[]
    loss=t.zeros((),dtype=t.double,device='cuda')
    for x,y in zip(ids.split(8192),targets.split(8192)):
        scores=model(x)
        rows.append(scores.argmax(1))
        loss+=F.cross_entropy(scores,y,reduction='sum')
    pred=t.cat(rows)
    assert t.isfinite(loss)
    stats=[float(loss/(len(ids)*math.log(2))),float((pred==targets).double().mean()*100)]
    if ref is not None:stats.append(float((pred!=ref).double().mean()*100))
    return stats,pred

def main(folder):
    t.set_num_threads(3)
    dest=folder/'packed'
    dest.mkdir(exist_ok=True)
    data=prepare()
    info={k:[] for k in MODES}
    for seed in range(5):
        original,meta=checkpoint('kron',seed,folder.name)
        verify_training(meta)
        model=load('kron',original,'cuda',native=True)
        reference={name:evaluate(model,x,y) for name,(x,y,_) in data.items()}
        ev=json.loads((folder/'eval'/f'kron_{seed}.json').read_bytes())
        assert ev['sha']==meta['sha']
        for name,(measured,_) in reference.items():
            ref=ev['books'][name]['metrics']
            np.testing.assert_allclose(measured,[ref[0],100*ref[1]],rtol=0,atol=2e-6)
        for k in MODES:
            path=dest/f'kron_{seed}.{k}'
            path.write_bytes(pack(original,k))
            packed=path.read_bytes()
            raw=decode(packed,k)
            model=load('kron',raw,'cuda',native=True)
            metrics={}
            for name,(x,y,_) in data.items():
                base,top=reference[name]
                stats,_=evaluate(model,x,y,top)
                metrics[name]=dict(bpc=stats[0],acc=stats[1],delta_bpc=stats[0]-base[0],delta_acc=stats[1]-base[1],changed_pct=stats[2])
            info[k].append(dict(source=meta['sha'],sha=hashlib.sha256(packed).hexdigest(),
                                bytes=len(packed),seed=seed,metrics=metrics))
            print(k,seed,len(packed),round(np.mean([metrics[b]['changed_pct'] for b in BOOKS]),5),flush=True)
    summary={}
    for k,obj in info.items():
        stats={f:float(np.mean([r['metrics'][b][f] for b in BOOKS for r in obj]))
               for f in ('bpc','acc','delta_bpc','delta_acc','changed_pct')}
        for f in ('delta_bpc','delta_acc'):
            stats['mean_abs_'+f]=float(np.mean([abs(r['metrics'][b][f]) for b in BOOKS for r in obj]))
        stats.update(bytes=obj[0]['bytes'],factor_bytes={'fp16':5120,'q8':2720,'q4':1440,'group8':2368}[k])
        stats['low_drift']=bool(stats['mean_abs_delta_bpc']<=.001 and stats['mean_abs_delta_acc']<=.05 and stats['changed_pct']<.2)
        print(k,stats,flush=True)
        summary[k]=stats
    (folder/'precision.json').write_text(json.dumps(dict(summary=summary,details=info),indent=2,allow_nan=False))

if __name__=='__main__':main(OUT/sys.argv[1])
