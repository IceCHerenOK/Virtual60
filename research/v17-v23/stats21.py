"""Small-sample paired inference; the three books are fixed, not a population sample."""
import json,sys,itertools,math
from pathlib import Path
import numpy as np
from scipy.stats import t as student
def compare(x,y):
    diff=np.array(x)-np.array(y)
    n=len(diff)
    mean=float(diff.mean())
    radius=float(diff.std(ddof=1)*student.ppf(.975,n-1)/math.sqrt(n))
    exact=np.array(list(itertools.product([-1,1],repeat=n)))@diff/n
    return dict(mean=mean,paired_t95=[mean-radius,mean+radius],positive=int((diff>0).sum()),diff=diff.tolist(),
                signflip_p_two_sided=float(np.mean(abs(exact)>=abs(mean)-1e-12)))
def stats(folder):
    sel=json.loads((folder/'selection.json').read_bytes())
    summary={}
    for k in sel['val_bpc']:
        recs=[];records=[]
        for i in range(5):
            f=k.replace(':','_')+'_'+str(i)+'.json'
            df=json.loads((folder/'eval'/f).read_bytes())
            r=json.loads((folder/f).read_bytes())
            assert df['sha']==r['sha'] and df['model']==k and df['seed']==i
            assert df['deployment']['total']==r['weight_bytes']-64
            recs.append(df)
            records.append(r)
        perbook=np.array([[df['actual'][b] for b in ('emma','moreau','earnest','shakespeare')] for df in recs])
        perbook[:,:,1]*=100
        x=perbook[:,:3].mean(axis=1)
        fields=('weight_bytes','bank_bytes','logical','training_parameters','num_codes')
        info={h:records[0][h] for h in fields}
        info.update(times_s=float(np.mean([r['train_seconds'] for r in records])),training_peak=max(r['peak_training'] for r in records),
                    validation=sel['val_bpc'][k],per_book=perbook.mean(axis=0).tolist(),mean_bpc=float(x[:,0].mean()),mean_acc=float(x[:,1].mean()),
                    sd_bpc=float(x[:,0].std(ddof=1)),bpc=x[:,0].tolist(),acc=x[:,1].tolist(),
                    delta_reference=max(df['max_bpc_change'] for df in recs))
        summary[k]=info
        print(k,info['weight_bytes'],info['bank_bytes'],'bpc %.5f +/- %.5f acc %.3f'%(info['mean_bpc'],info['sd_bpc'],info['mean_acc']))
    comparisons={}
    control=sel.get('control')
    for k,x in summary.items():
        for b in dict.fromkeys([control,'dense-16-256','direct-16-256:fixed','direct-16-256']):
            if b==k or b not in summary:continue
            y=summary[b]
            comparisons[k+' vs '+b]=dict(bpc_gain=compare(y['bpc'],x['bpc']),acc_gain_pp=compare(x['acc'],y['acc']))
    (folder/'summary.json').write_text(json.dumps(dict(metrics=summary,comparisons=comparisons),indent=2,allow_nan=False))
    if control:
        for k in ('direct-16-256',sel.get('grouped')):
            if k in summary:print(k,'vs',control,comparisons[k+' vs '+control])
if __name__=='__main__':stats(Path('v21')/sys.argv[1])
