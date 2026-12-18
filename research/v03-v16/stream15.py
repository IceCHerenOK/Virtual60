from critic15 import *
from stream14 import Stream
import argparse
class Guided(Stream):
    def __init__(self,m,net,threshold):
        super().__init__(m)
        self.net,self.threshold=net,threshold
    @t.inference_mode()
    def push(self,ids,rollback=True):
        assert self.used<L and ids.shape==(1,1)
        x=self.m.emb(ids)+self.m.pos[self.used]
        mem=x.new_zeros(1,1,16)
        prev=None
        for i in range(8):
            j=i%2
            c=self.m.cells[j]
            if i<2:
                k,v=c.cache(x)
                self.buf[j,0,:,:,self.used:self.used+1]=k
                self.buf[j,1,:,:,self.used:self.used+1]=v
            kv=self.buf[j,:,:,:,:self.used+1].unbind()
            x,mem=c(x,mem,kv,first=i<2,causal=False)
            if j:
                z=self.m.head(x)[0,0]
                o=self.net(features(z,z if prev is None else prev,i//2))
                conf,gain,back=o.tolist()
                if gain<=self.threshold or i==7:
                    self.used+=1
                    undo=rollback and prev is not None and back>0
                    return (prev if undo else z),i+1,undo,(old if undo else conf)
                prev,old=z,conf
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,choices=range(3),default=0)
    p.add_argument('--prompt',default='ROMEO:\nI ')
    p.add_argument('--length',type=int,default=150)
    p.add_argument('--no-rollback',action='store_true')
    args=p.parse_args()
    if not args.prompt or args.length<1 or any(c not in alphabet for c in args.prompt):p.error('Alphabet '+repr(''.join(alphabet)))
    cache=Guided(*load15(args.seed))
    ids=t.tensor([[alphabet.index(c) for c in args.prompt]],device='cuda')
    t.manual_seed(42)
    depths=[]
    backs=0
    for j in range(args.length):
        if j==0 or cache.used==L:cache.prefill(ids[:,-L:-1])
        logits,n,back,_=cache.push(ids[:,-1:],not args.no_rollback)
        depths.append(n)
        backs+=back
        ids=t.cat([ids,t.multinomial((logits/.85).softmax(0),1)[None]],1)
    print(''.join(alphabet[i] for i in ids[0].tolist()))
    print('depths',{i:depths.count(i) for i in sorted(set(depths))},'rollbacks',backs)
