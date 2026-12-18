from build8 import *
import ctypes as ct
lib=ct.CDLL(str(base/'v9/feedback3.dll'))
lib.solve9.argtypes=[ct.c_void_p]*5+[ct.c_int]*3+[ct.c_void_p]
def solve(w,h):
    n,k=w.shape
    assert n%4==0 and k%128==0
    x=w.float().contiguous()
    h.diagonal().add_(h.diagonal().mean()*.025)
    u=t.linalg.cholesky(t.cholesky_inverse(t.linalg.cholesky(h)),upper=True).contiguous()
    data=t.empty((n,k//128,52),dtype=t.uint8,device='cuda')
    q=t.empty_like(w)
    for j in range(0,k,128):
        _,meta,_=quant(x[:,j:j+128],128,3,h.diagonal()[j:j+128])
        meta=meta.contiguous()
        c=t.empty((n,128),dtype=t.uint8,device='cuda')
        e=t.empty((n,128),device='cuda')
        err=lib.solve9(*[a.data_ptr() for a in (x,u,meta,c,e)],n,k,j,t.cuda.current_stream().cuda_stream)
        assert not err
        if j+128<k:x[:,j+128:]-=e@u[j:j+128,j+128:]
        data[:,j//128,:4]=meta.view(t.uint8).reshape(n,4)
        data[:,j//128,4:]=pack(c,3).view(n,48)
        q[:,j:j+128]=(meta[:,0,:1].float()+meta[:,0,1:].float()*c).half()
    return data,q

def table(f,w,b):
    # Refit affine parameters for the selected discrete codes.
    for block in w.split(2048):
        x=block.float().view(-1,128)
        _,meta,c=quant(block,128,b)
        c=c.view(-1,128).float()
        for _ in range(5):
            avg=c.mean(1,True)
            centered=c-avg
            s=((centered*x).sum(1,True)/centered.square().sum(1,True).clamp_min(1)).half().float().clamp_min(2**-24)
            a=(x.mean(1,True)-s*avg).half().float()
            c=((x-a)/s).round().clamp(0,2**b-1)
        data=t.cat([t.cat([a,s],1).half().view(t.uint8),pack(c.byte(),b).view(len(x),-1)],1)
        f.write(data.cpu().numpy().tobytes())
@t.inference_mode()
def build():
    tok=setup()
    m=original()
    text=Path('input.txt').read_text(encoding='utf8')
    ids=t.tensor([tok.encode(text[j:j+4000])[:256] for j in range(0,960000,30000)],device='cuda')
    split=151936
    names=[name for name,l in m.model.named_modules() if isinstance(l,t.nn.Linear)]
    size=249719040+(151936-36864)*112
    plan={n:4 for n in names}
    rows=list(csv.DictReader(open('v8/sensitivity.csv')))
    for row in sorted(rows,key=lambda r:float(r['relative_mse_3'])-float(r['relative_mse_4'])):
        if size<=250000000: break
        plan[row['name']]=3
        size-=int(row['elements'])//8
    print('3bit matrices',list(plan.values()).count(3),size)
    prior=open('v9/qwen.v9','rb')
    prior.seek(59580672)
    with open('v9/table.v9','wb') as f,open('v9/errors3.csv','w') as log:
        f.write(b'V9TB'+json.dumps([split,[plan[n] for n in names]]).encode().ljust(4092))
        for w in m.parameters():
            if w.ndim==1:f.write(w.cpu().numpy().tobytes())
        emb=m.model.embed_tokens.weight
        table(f,emb[:split],4)
        print('table bytes up to',f.tell(),flush=True)
        order=[]
        log.write('name,round_mse,feedback_mse,chosen\n')
        def hook(name):
            def process(layer,args,out):
                old=prior.read(layer.weight.numel()*68//128)
                if plan[name]==4:
                    f.write(old)
                    order.append(name)
                    return
                x=args[0].flatten(0,1)
                h=x.float().T@x.float()/len(x)
                w=layer.weight
                r,meta,c=quant(w,128,3,h.diagonal())
                data,q=solve(w,h)
                def loss(z):return float((F.linear(x[::8],z-w).float()).square().mean())
                a,b=loss(r),loss(q)
                if a<b:data=t.cat([meta.view(t.uint8),pack(c,3).view(*meta.shape[:2],-1)],-1)
                f.write(data.cpu().numpy().tobytes())
                log.write(f'{name},{a},{b},{int(b<=a)}\n')
                order.append(name)
                if len(order)%28==0:print('layers',len(order),flush=True)
            return process
        for name in names:m.model.get_submodule(name).register_forward_hook(hook(name))
        m.model(ids,use_cache=False)
        assert order==names
        f.write(bytes(24*896*2))
        print('total',f.tell(),flush=True)
        assert f.tell()==size
if __name__=='__main__':build()
