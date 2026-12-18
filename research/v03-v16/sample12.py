from verify12 import lazy,read,t,alphabet,kinds,L
import argparse
@t.inference_mode()
def run():
    p=argparse.ArgumentParser()
    p.add_argument('--kind',choices=kinds,default='route')
    p.add_argument('--seed',type=int,choices=range(3),default=0)
    p.add_argument('--prompt',default='ROMEO:\nI ')
    p.add_argument('--length',type=int,default=150)
    opts=p.parse_args()
    if not opts.prompt or any(c not in alphabet for c in opts.prompt) or opts.length<0:p.error('Expected a non-empty prompt from '+repr(''.join(alphabet)))
    m=read(opts.kind,opts.seed)
    t.manual_seed(42)
    seq=t.tensor([[alphabet.index(c) for c in opts.prompt]],device='cuda')
    counts=[]
    for _ in range(opts.length):
        x=seq[:,-L:]
        if opts.kind=='route':
            logits,count=lazy(m,x)
            counts.append(count)
        else:logits=m(x)
        prob=(logits[:,-1]/.85).softmax(-1)
        seq=t.cat([seq,t.multinomial(prob,1)],1)
    print(''.join(alphabet[i] for i in seq[0].tolist()))
    if counts:print('Mean blocks synthesized per context out of 9:',sum(counts)/len(counts))
if __name__=='__main__':run()
