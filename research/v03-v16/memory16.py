from twin14 import *
from numba import njit
import hashlib
root16=Path('v16')
def book():
    raw=Path('sense.txt').read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='7bcd77c45cb32fb8d9f89402561270cc6a911c0a4e20667176d5be779fc3974a'
    text=raw.decode('utf8').split('*** START OF')[1].split('***',1)[1].split('*** END OF')[0]
    text=re.sub(r'\s+',' ',text.translate({8216:39,8217:39,8220:34,8221:34,8212:45}))
    return t.tensor([alphabet.index(c) for c in text if c in alphabet])
@njit(cache=True)
def scan(table,chars,guess,update,errors):
    # Three direct-mapped banks. Each stores the full suffix, character and support.
    n=len(guess)
    pred=np.full((n,3),-1,np.int16)
    counts=np.zeros((n,3),np.int16)
    context=0
    units=len(table)//4
    for i in range(n):
        context=((context<<6)|chars[i])&((1<<48)-1)
        for bank in range(3):
            length=3 if bank==0 else (5 if bank==1 else 8)
            if i+1<length:continue
            key=context&((1<<(6*length))-1)
            h=key^(key>>21)
            h=(h*2654435761)&0x7fffffffffffffff
            slot=bank*units+((h^(h>>17))&((units if bank<2 else 2*units)-1))
            word=table[slot]
            support=word>>54
            match=support>0 and (word&((1<<48)-1))==key
            if match:
                pred[i,bank]=(word>>48)&63
                counts[i,bank]=support
        # The target is available only after all banks have emitted their predictions.
        if not update:continue
        y=chars[i+1]
        insert=not errors or y!=guess[i]
        for bank in range(3):
            length=3 if bank==0 else (5 if bank==1 else 8)
            if i+1<length:continue
            key=context&((1<<(6*length))-1)
            h=key^(key>>21)
            h=(h*2654435761)&0x7fffffffffffffff
            slot=bank*units+((h^(h>>17))&((units if bank<2 else 2*units)-1))
            c=counts[i,bank]
            if c>0 and pred[i,bank]==y:
                table[slot]=key|(y<<48)|(min(255,c+1)<<54)
            elif c>1:table[slot]-=1<<54
            elif insert:table[slot]=key|(y<<48)|(1<<54)
            elif c==1:table[slot]=0
    return pred,counts
def suggestions(table,chars,guess,update,errors):
    pred,count=scan(table,chars,guess,update,errors)
    bank=(count>0).sum(1)
    j=np.where(count[:,2]>0,2,np.where(count[:,1]>0,1,0))
    i=np.arange(len(j))
    return pred[i,j].astype('int64'),count[i,j].astype('int64'),j
def mix(p,info,strength):
    pred,count,j=info
    # Long matches and repeated confirmations carry more weight.
    w=strength*np.choose(j,[.12,.50,1.0])*np.minimum(2.,np.sqrt(count))
    w=t.from_numpy(w.astype('f')).to(p.device).view(-1,1)
    candidate=t.from_numpy(pred.clip(0)).to(p.device).view(-1,1)
    return (p.scatter_add(1,candidate,w))/(1+w)
@t.inference_mode()
def prepare(m,data):
    data=data.cuda()
    windows=data.unfold(0,L+1,L)
    n=len(windows)*L
    p=t.cat([list(m.passes(v[:,:-1],4))[-1].flatten(0,1).softmax(-1) for v in windows.split(256)])
    return data[:n+1].cpu().numpy(),p,p.argmax(1).cpu().numpy(),data[1:n+1]
def bpc(p,y):
    return float(-p.gather(1,y[:,None]).clamp_min(1e-30).log2().mean())
def metric(q,y,guess):
    orig=t.from_numpy(guess).to(y.device)==y
    win=q.argmax(1)==y
    return float(win.float().mean()),bpc(q,y),int((win&~orig).sum()),int((orig&~win).sum())
def tune(m,seed):
    chars,_,guess,_=prepare(m,a[900000:960000])
    dev,p,g,y=prepare(m,a[960000:1000000])
    configs={}
    for kb in (4,16,64):
        for errors in (True,False):
            table=np.zeros(kb*128,np.int64)
            scan(table,chars,guess,True,errors)
            key=f'{seed}-{kb}-{int(errors)}'
            table.tofile(root16/(key+'.mem'))
            info=suggestions(table.copy(),dev,g,True,errors)
            options=[(bpc(mix(p,info,w),y),w) for w in [0.,.01,.025,.05,.1,.2,.3,.5,.75,1.]]
            configs[key]=min(options)[1]
    (root16/f'config{seed}.json').write_text(json.dumps(configs))
    print(seed,configs,flush=True)
    return configs
@t.inference_mode()
def evaluate(m,seed,name,data,configs,writer):
    chars,p,g,y=prepare(m,data)
    def row(kb,mode,kind,w,hit,q):
        r=metric(q,y,g)
        writer.writerow([seed,name,len(y),kb,mode,kind,w,hit,*r])
        if kb in (0,16):print(seed,name,kb,mode,kind,*r,flush=True)
    row(0,'baseline','none',0,0,p)
    for key,w in configs.items():
        _,kb,flag=map(int,key.split('-'))
        for mode in ('frozen','online','empty'):
            if not flag and mode!='online':continue
            table=np.fromfile(root16/(key+'.mem'),np.int64)
            if mode=='empty':table.fill(0)
            info=suggestions(table,chars,g,mode!='frozen',bool(flag))
            row(kb,mode,'errors' if flag else 'all',w,float((info[1]>0).mean()),mix(p,info,w))
if __name__=='__main__':
    print(t.__version__,t.cuda.get_device_name())
    tests={'sense':book(),'shakespeare':a[1000000:],'middlemarch':novel()}
    with (root16/'scores.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['seed','corpus','n','KiB','mode','kind','strength','hit','accuracy','bpc','fixed','broken'])
        for seed in range(3):
            m=reload14('full',seed)
            before=nn.utils.parameters_to_vector(m.parameters()).detach().clone()
            configs=tune(m,seed)
            for name,data in tests.items():
                evaluate(m,seed,name,data,configs,writer)
                f.flush()
            assert t.equal(before,nn.utils.parameters_to_vector(m.parameters()))
            print('weights unchanged',seed,flush=True)
