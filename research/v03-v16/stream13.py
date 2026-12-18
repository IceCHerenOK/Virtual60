from eval13 import *
import argparse
class Cache:
    def __init__(self,m):
        self.m=m
        self.buf=t.empty(2,1,4,L,16,device='cuda')
        self.used=0
    def push(self,ids,depth=10,th=None):
        b=ids.size(1)
        assert ids.size(0)==1 and self.used+b<=L and b>0
        anchor,k,v=self.m.start(ids,self.used)
        self.buf[0,:,:,self.used:self.used+b]=k
        self.buf[1,:,:,self.used:self.used+b]=v
        self.used+=b
        anchor=anchor[:,-1:].contiguous()
        x=anchor
        k,v=self.buf[:,:,:,:self.used].unbind()
        for i in range(1,depth+1):
            d,g=self.m.update(x,k,v,False)
            x,change=fused(x,anchor,d,g)
            if th is not None and i>=2 and change.item()<=th**2:break
        return self.m.logits(x)[0,0],i
class DenseCache:
    def __init__(self,m):
        self.m=m
        self.buf=t.empty(3,2,1,4,L,16,device='cuda')
        self.used=0
    def push(self,ids,*args):
        assert self.used<L and ids.shape==(1,1)
        x=self.m.emb(ids)+self.m.pos[self.used]
        for j,layer in enumerate(self.m.blocks):
            q,k,v=layer.qkv(layer.norm(x)).view(1,1,3,4,16).permute(2,0,3,1,4).unbind()
            self.buf[j,0,:,:,self.used:self.used+1]=k
            self.buf[j,1,:,:,self.used:self.used+1]=v
            k,v=self.buf[j,:,:,:,:self.used+1].unbind()
            ctx=F.scaled_dot_product_attention(q,k,v)
            x=x+layer.proj(ctx.reshape(1,1,64))
            x=x+ff(layer.pre(x),self.m.tables[j],False)
        self.used+=1
        return self.m.head(self.m.norm(x))[0,0],3
@t.inference_mode()
def generate():
    p=argparse.ArgumentParser()
    p.add_argument('--prompt',default='ROMEO:\nI ')
    p.add_argument('--length',type=int,default=200)
    p.add_argument('--depth',type=int,default=0,help='0 adaptive, 1..100 fixed')
    p.add_argument('--seed',type=int,choices=range(3),default=0)
    args=p.parse_args()
    if not args.prompt or args.length<1 or not 0<=args.depth<=100 or any(c not in alphabet for c in args.prompt):p.error('Use the model alphabet '+repr(''.join(alphabet)))
    m=restore(10,args.seed)
    th=None if args.depth else float((folder/f'th{args.seed}.txt').read_text())
    ids=t.tensor([[alphabet.index(c) for c in args.prompt]],device='cuda')
    t.manual_seed(42)
    cache=Cache(m)
    counts=[]
    for j in range(args.length):
        # Absolute positions change after the window slides.
        if cache.used==L:cache.used=0
        logits,n=cache.push(ids[:,-L:] if not cache.used else ids[:,-1:],args.depth or 10,th)
        counts.append(n)
        ids=t.cat([ids,t.multinomial((logits/.85).softmax(0),1)[None]],1)
    print(''.join(alphabet[i] for i in ids[0].tolist()))
    print('mean depth',sum(counts)/len(counts))
if __name__=='__main__':generate()
