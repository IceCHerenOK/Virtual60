"""Load a compact language model without a training bank or persistent dense FFN."""
from model21 import *
import lang21
import argparse

class Packed(nn.Module):
    def __init__(self,raw,device='cuda',half=True,source=None):
        super().__init__()
        
        s,trunk,fp,codes=unpack(raw)
        self.spec=s
        self.core=core_from(trunk,device,half)
        self.register_buffer('fp',t.from_numpy(fp).to(device))
        self.register_buffer('codes',t.from_numpy(codes).to(device))
        self.plan=None
        if s.grouped:
            self.plan=lang21.parse(lang21.emit(s.layout,s.g,s.h) if source is None else source)
            p=self.plan
            if (p.layout,p.group,p.hidden)!=(s.layout,s.g,s.h):raise ValueError('program and checkpoint do not match')
            if p.code_bytes!=codes.size or p.book_bytes!=fp.nbytes:raise ValueError('incompatible byte count')
            if self.fp.is_cuda:from fused21 import pair as op
            else:op=None
        elif source is not None:raise ValueError('only group programs may use .v60')
        elif s.layout=='scalar':
            if not self.fp.is_cuda:raise ValueError('use explicit() for scalar CPU reference')
            from scalar21 import pair as op
        else:op=None
        self.op=op
        if self.fp.nbytes+self.codes.nbytes!=s.bank_bytes:raise AssertionError
        self.requires_grad_(False)
        self.eval()
    def ff(self,x,i):
        if self.plan:
            p=self.plan
            if self.fp.is_cuda:
                return self.op(x.float().contiguous(),self.fp,self.codes,p.layout,i,p.hidden).to(x.dtype)
            return t.from_numpy(p.pair(x.float().numpy(),self.fp.numpy(),self.codes.numpy(),i)).to(x.dtype)
        if self.spec.layout=='scalar':
            return self.op(x.float().contiguous(),self.fp,self.codes,self.spec.g,i,self.spec.h).to(x.dtype)
        return F.gelu(x@self.fp[2*i].to(x.dtype).T)@self.fp[2*i+1].to(x.dtype)
    def forward(self,ids):
        return self.core(ids,self.ff)
    def memory(self):
        def size(m):return sum(x.nbytes for x in (*m.parameters(),*m.buffers()))
        n=size(self)
        return {'total':n,'core':size(self.core),'ffn':n-size(self.core),'codes':self.codes.nbytes}

@t.inference_mode()
def generate(m,prompt,count,temperature,seed):
    if not prompt or set(prompt)-set(ALPHABET):
        raise ValueError('Use nonempty text in the training alphabet: '+repr(ALPHABET))
    if not 0<=count<=4096 or not 0<=temperature<=10:raise ValueError('invalid length or temperature')
    rng=t.Generator(device='cpu').manual_seed(seed)
    ids=encode(prompt).to(m.fp.device)
    for _ in range(count):
        logits=m(ids[None,-CONTEXT:])[0,-1].float()
        token=logits.argmax().reshape(1) if not temperature else t.multinomial((logits.cpu()/temperature).softmax(0),1,generator=rng).to(ids.device)
        ids=t.cat([ids,token])
    return ''.join(ALPHABET[k] for k in ids.tolist())

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('checkpoint',type=Path)
    parser.add_argument('--program',type=Path,help='Optional custom .v60 plan, checked against the checkpoint')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--prompt',default='ROMEO:')
    parser.add_argument('--count',type=int,default=128)
    parser.add_argument('--seed',type=int,default=7)
    parser.add_argument('--temperature',type=float,default=.85)
    parser.add_argument('--at',nargs=3,type=int,metavar=('MATRIX','ROW','COLUMN'))
    args=parser.parse_args()
    t.set_num_threads(2)
    src=args.program.read_text(encoding='utf-8-sig') if args.program else None
    m=Packed(args.checkpoint.read_bytes(),args.device,half=args.device=='cuda',source=src)
    print(m.spec,m.memory())
    if args.at is not None:
        if not m.plan:parser.error('expected a group model')
        print(m.plan.at(m.fp.cpu().numpy(),m.codes.cpu().numpy(),*args.at))
    else:print(generate(m,args.prompt,args.count,args.temperature,args.seed))
if __name__=='__main__':main()

