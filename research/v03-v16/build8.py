from common8 import *
from collections import defaultdict
import csv
def quant(w,g,b,importance=None):
    rows,cols=w.shape
    x=w.float().view(rows,-1,g)
    d=(1<<b)-1
    mn=x.amin(-1,True)
    mx=x.amax(-1,True)
    best=t.full_like(mn,float('inf'))
    for ratio in (1.,.98,.96,.93,.90,.86) if importance is not None else (1.,.96,.9,.84):
        low=(mn+(mx-mn)*((1-ratio)/2)).half().float()
        step=((mx-mn)*ratio/d).half().float().clamp_min(2**-24)
        c=((x-low)/step).round().clamp(0,d)
        loss=(x-(low+c*step)).square()
        if importance is not None:loss*=importance.view(1,-1,g)
        err=loss.sum(-1,True)
        mask=err<best
        if ratio==1.:a,s=low,step
        else:a,s=t.where(mask,low,a),t.where(mask,step,s)
        best=t.minimum(err,best)
    code=((x-a)/s).round().clamp(0,d)
    return (a+code*s).half().reshape_as(w),t.cat([a,s],-1).half(),code.byte()
def pack(c,b):
    if b==4:return (c[...,::2]|(c[...,1::2]<<4)).flatten()
    v=c.view(-1,8).int()
    u=(v<<(3*t.arange(8,dtype=t.int32,device='cuda'))).sum(1,dtype=t.int32)
    return t.stack([u,u>>8,u>>16],1).byte().flatten()
def write(f,w,g,b,imp=None):
    for chunk in w.split(2048):
        approx,meta,c=quant(chunk,g,b,imp)
        data=t.cat([meta.view(t.uint8),pack(c,b).view(*meta.shape[:2],-1)],-1)
        f.write(data.cpu().numpy().tobytes())
        chunk.copy_(approx)
def monitor(m,ids):
    activ={}
    hooks=[]
    for name,l in m.model.named_modules():
        if isinstance(l,t.nn.Linear):
            def capture(layer,args,out,key=name):
                x=args[0].flatten(0,1)[::8].contiguous()
                activ[key]=x
            hooks.append(l.register_forward_hook(capture))
    m.model(ids,use_cache=False)
    for h in hooks:h.remove()
    stats={}
    with open('v8/sensitivity.csv','w',newline='') as f:
        out=csv.writer(f)
        out.writerow(['name','elements','relative_mse_3','relative_mse_4','relative_mse_4_fine'])
        for name,x in activ.items():
            w=m.model.get_submodule(name).weight
            imp=x.float().square().mean(0)
            target=F.linear(x,w).float()
            loss=[]
            for g,b in ((128,3),(128,4),(64,4)):
                q=quant(w,g,b,imp)[0]
                loss.append(float((F.linear(x,q).float()-target).square().mean()/target.square().mean()))
            out.writerow([name,w.numel(),*loss])
            stats[name]=(imp,loss)
    return stats
@t.inference_mode()
def build():
    tok=setup()
    m=original()
    ids=calibration(tok)
    stats=monitor(m,ids)
    print('calibrated',len(stats),flush=True)
    split=16384
    weights=dict(m.named_parameters())
    emb=m.model.embed_tokens.weight
    layout={name:128 for name in stats}
    small=sum(w.numel()*2 for w in weights.values() if w.ndim==1)
    used=4096+small+24*896*2+sum(w.numel()*17//32 for w in weights.values() if w.ndim==2)-(len(emb)-split)*896//8
    for name in sorted(stats,key=lambda k:(stats[k][1][1]-stats[k][1][2])/m.model.get_submodule(k).weight.numel(),reverse=True):
        cost=m.model.get_submodule(name).weight.numel()//32
        if used+cost<=250000000 and stats[name][1][1]>stats[name][1][2]:
            layout[name]=64
            used+=cost
    print('planned',used,'fine',list(layout.values()).count(64),flush=True)
    # Teacher targets for sequential correction.
    ref=m.model(ids,use_cache=False,output_hidden_states=True).hidden_states
    with open('v8/qwen.v8','wb') as f:
        header=json.dumps([split,list(layout.values())]).encode()
        f.write(b'V8GS'+header.ljust(4092))
        for name,w in weights.items():
            if w.ndim==1:f.write(w.cpu().numpy().tobytes())
        write(f,emb[:split],128,4)
        write(f,emb[split:],128,3)
        for key,g in layout.items():write(f,m.model.get_submodule(key).weight,g,4,stats[key][0])
        assert f.tell()+24*896*2==used
        # Apply previous corrections before estimating the next residual.
        corrections=[]
        hooks=[]
        for i,layer in enumerate(m.model.layers):
            def adjust(layer,args,out,i=i):
                z=out[0]
                bias=(ref[i+1].float()-z.float()).mean((0,1)).half() if i<23 else t.zeros(896,device='cuda',dtype=t.float16)
                corrections.append(bias)
                return (z+bias,)+out[1:]
            hooks.append(layer.register_forward_hook(adjust))
        m.model(ids,use_cache=False)
        for h in hooks:h.remove()
        f.write(t.stack(corrections).cpu().numpy().tobytes())
    print('saved',Path('v8/qwen.v8').stat().st_size,flush=True)
if __name__=='__main__':build()
