from eval14 import *
import argparse
class Stream:
    def __init__(self,m):
        self.m=m
        self.buf=t.empty(2,2,1,4,L,16,device='cuda')
        self.used=0
    @t.inference_mode()
    def push(self,ids,depth=8,threshold=None):
        assert self.used<L and ids.shape==(1,1) and depth>=2 and depth%2==0
        x=self.m.emb(ids)+self.m.pos[self.used]
        mem=x.new_zeros(1,1,16)
        prev=None
        for i in range(depth):
            j=i%2
            c=self.m.cells[j]
            if i<2:
                k,v=c.cache(x)
                self.buf[j,0,:,:,self.used:self.used+1]=k
                self.buf[j,1,:,:,self.used:self.used+1]=v
            kv=self.buf[j,:,:,:,:self.used+1].unbind()
            x,mem=c(x,mem,kv,first=i<2,causal=False)
            if threshold is not None and j==1:
                logits=self.m.head(x)[0,0]
                if prev is not None and float(change(logits,prev))<=threshold:break
                prev=logits
        self.used+=1
        if threshold is None:logits=self.m.head(x)[0,0]
        return logits,i+1
    @t.inference_mode()
    def prefill(self,ids):
        assert ids.shape[0]==1 and ids.shape[1]<L
        self.used=ids.shape[1]
        if self.used==0:return
        x=self.m.emb(ids)+self.m.pos[:self.used]
        for j,c in enumerate(self.m.cells):
            k,v=c.cache(x)
            self.buf[j,0,:,:,:self.used]=k
            self.buf[j,1,:,:,:self.used]=v
            if j==0:x,_=c(x,x.new_zeros(1,self.used,16),(k,v),first=True)
def threshold(kind,seed):
    return float((dest/f'{kind}{seed}.txt').read_text())
@t.inference_mode()
def generate():
    p=argparse.ArgumentParser()
    p.add_argument('--prompt',default='ROMEO:\nI ')
    p.add_argument('--length',type=int,default=150)
    p.add_argument('--depth',type=int,choices=[0,2,4,6,8,16],default=0)
    p.add_argument('--threshold',type=float)
    p.add_argument('--kind',choices=['full','plain'],default='full')
    p.add_argument('--seed',type=int,choices=range(3),default=0)
    args=p.parse_args()
    if not args.prompt or args.length<1 or any(c not in alphabet for c in args.prompt):p.error('Use the model alphabet '+repr(''.join(alphabet)))
    m=reload14(args.kind,args.seed)
    th=threshold(args.kind,args.seed) if args.threshold is None else args.threshold
    ids=t.tensor([[alphabet.index(c) for c in args.prompt]],device='cuda')
    t.manual_seed(42)
    cache=Stream(m)
    counts=[]
    for j in range(args.length):
        if j==0 or cache.used==L:cache.prefill(ids[:,-L:-1])
        logits,n=cache.push(ids[:,-1:],args.depth or 8,None if args.depth else th)
        counts.append(n)
        ids=t.cat([ids,t.multinomial((logits/.85).softmax(0),1)[None]],1)
    print(''.join(alphabet[i] for i in ids[0].tolist()))
    print('depths',{i:counts.count(i) for i in sorted(set(counts))})
if __name__=='__main__':generate()



