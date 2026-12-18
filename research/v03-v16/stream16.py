from memory16 import *
from stream14 import Stream
import argparse
class Memory:
    def __init__(self,table,strength=1.):
        self.table=table
        assert table.nbytes in (4096,16384,65536)
        self.strength=strength
        self.ctx=0
        self.seen=0
        self.pending=None
    def predict(self,symbol,prob):
        assert self.pending is None
        self.ctx=((self.ctx<<6)|int(symbol))&((1<<48)-1)
        self.seen+=1
        u=len(self.table)//4
        records=[]
        result=prob.copy()
        match=None
        for offset,length,size,weight in [(0,3,u,.12),(u,5,u,.50),(2*u,8,2*u,1.)]:
            if self.seen<length:continue
            key=self.ctx% (64**length)
            h=((key^(key>>21))*2654435761)%(2**63)
            slot=offset+(h^(h>>17))%size
            word=int(self.table[slot])
            count=word>>54 if word%(2**48)==key else 0
            token=(word>>48)%64
            records.append((slot,key,count,token))
            if count:match=(token,weight*min(2.,math.sqrt(count))*self.strength)
        self.pending=(records,int(prob.argmax()))
        if match:
            token,w=match
            result[token]+=np.float32(w)
            result/=np.float32(1)+np.float32(w)
        return result
    def observe(self,actual=None):
        records,guess=self.pending
        self.pending=None
        if actual is None:return
        y=int(actual)
        for slot,key,c,p in records:
            if c and p==y:c=min(255,c+1)
            elif c>1:c-=1
            elif y!=guess:p,c=y,1
            elif c==1:c=0
            else:continue
            self.table[slot]=(c<<54)+(p<<48)+key if c else 0
def memory(seed,kb,file=None):
    key=f'{seed}-{kb}-1'
    p=Path(file) if file else root16/(key+'.mem')
    assert p.stat().st_size==kb*1024
    return Memory(np.fromfile(p,np.int64),json.loads((root16/f'config{seed}.json').read_text())[key])
@t.inference_mode()
def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,choices=range(3),default=0)
    parser.add_argument('--kb',type=int,choices=[4,16,64],default=64)
    parser.add_argument('--prompt',default='ROMEO:\nI ')
    parser.add_argument('--learn',help='UTF-8 text with verified continuations')
    parser.add_argument('--load')
    parser.add_argument('--save')
    parser.add_argument('--length',type=int,default=120)
    args=parser.parse_args()
    if not args.prompt or any(c not in alphabet for c in args.prompt):parser.error('Use alphabet '+repr(''.join(alphabet)))
    mem=memory(args.seed,args.kb,args.load)
    m=reload14('full',args.seed)
    if args.learn:
        if not args.save:parser.error('Use --save with --learn')
        text=Path(args.learn).read_text(encoding='utf8')
        data=t.tensor([alphabet.index(c) for c in text if c in alphabet],dtype=t.long)
        if len(data)<65:parser.error('Need 65 supported characters')
        guesses=[]
        for x in data.unfold(0,L+1,L).split(256):
            y=x[:,:-1].cuda()
            guess=list(m.passes(y,4))[-1].argmax(-1).cpu().numpy().ravel()
            guesses.append(guess)
        guess=np.concatenate(guesses)
        n=len(guess)
        scan(mem.table,data[:n+1].numpy(),guess,True,True)
        with open(args.save,'xb') as f:mem.table.tofile(f)
        print('observed',n,'saved',args.save)
    cache=Stream(m)
    text=args.prompt
    rng=np.random.default_rng(42)
    for i in range(len(text)-1+args.length):
        if cache.used==64:cache.prefill(t.tensor([[alphabet.index(c) for c in text[i-63:i]]],device='cuda'))
        token=alphabet.index(text[i])
        logits,_=cache.push(t.tensor([[token]],device='cuda'),4)
        p=mem.predict(token,logits.softmax(0).cpu().numpy())
        mem.observe(None)
        if i+1==len(text):
            v=p.astype(float)**(1/.85)
            text+=alphabet[rng.choice(len(v),p=v/v.sum())]
    print(text)
if __name__=='__main__':run()


