"""Direct, sparse and product queries over trained 60-bit virtual tensors."""
from model22 import *
import state22,json,sys,argparse

def data_flat(raw,kind):
    v=np.frombuffer(raw,'<f4')
    if v.size!=(40952 if kind=='gru' else 40960) or not np.isfinite(v).all():raise ValueError('bad parameters')
    return v
def unpack_chain(flat):
    end=0
    cores=[]
    for a,b in zip(R,R[1:]):
        start=end
        end+=64*a*b
        cores.append(flat[start:end].reshape(64,a,b))
    assert end==len(flat)
    return cores

class Virtual:
    def __init__(self,kind,raw,source=None):
        if kind not in ('chain','state'):raise ValueError('expected a structured tensor')
        module=chain22 if kind=='chain' else state22
        if source is None:source=(OUT/'specs'/(kind+'.v60')).read_text(encoding='utf-8-sig')
        self.plan=module.parse(source)
        if self.plan.alphabet!=64 or (kind=='chain' and self.plan.ranks!=R):raise ValueError('unsupported program geometry')
        self.flat=data_flat(raw,kind)
        self.cores=unpack_chain(self.flat) if kind=='chain' else self.flat
        self.kind=kind
    def at(self,index):return self.plan.at(self.cores,index)
    def logits(self,context):return self.plan.logits(self.cores,context)
    def mix(self,probabilities):return self.plan.mix(self.cores,probabilities)
    def inner(self,other):
        if self.kind!=other.kind:raise ValueError('expected same tensor family')
        return self.plan.inner(self.cores,other.cores)
    def rms(self):return math.sqrt(self.inner(self)/(1<<60))

def predictor(kind,raw):
    if kind=='gru':return load(kind,raw,'cuda')
    from fused22 import logits
    weights=t.from_numpy(data_flat(raw,kind).copy()).cuda()
    return lambda x:logits(x.to(t.uint8).contiguous(),weights,kind)

def address_for(text):
    if len(text)!=10 or set(text)-set(ALPHABET):raise ValueError('expected 9 characters of context and 1 possible continuation')
    return int(address(encode(text)[None])[0])
def pieces(i):
    if not 0<=i<(1<<60):raise ValueError('outside [0,2^60)')
    return [(i>>(6*j))&63 for j in range(9,-1,-1)]
def describe(k,seed,folder='main'):
    if k not in NAMES or not 0<=seed<=999:raise ValueError(k)
    path=OUT/folder/f'{k}_{seed}.bin'
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=json.loads(path.with_suffix('.json').read_bytes())['sha']:raise ValueError('mismatched SHA256')
    return raw

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--kind',choices=['chain','state'],default='state')
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--program',type=Path)
    p=parser.add_mutually_exclusive_group()
    p.add_argument('--at',type=int)
    p.add_argument('--text',help='Ten characters: nine input, one target')
    p.add_argument('--generate',help='Initial text, at least nine characters')
    p.add_argument('--all',action='store_true',help='Compute RMS of all entries and uniform mean logits')
    parser.add_argument('--count',type=int,default=180)
    parser.add_argument('--temperature',type=float,default=.85)
    args=parser.parse_args()
    m=Virtual(args.kind,describe(args.kind,args.seed),args.program.read_text(encoding='utf-8-sig') if args.program else None)
    if args.generate is not None:
        text=args.generate
        if set(text)-set(ALPHABET) or len(text)<9 or not 0<=args.count<=4096 or not 0<args.temperature<=10:parser.error('invalid generation request')
        rng=np.random.default_rng(args.seed)
        for _ in range(args.count):
            scores=m.logits([ALPHABET.index(c) for c in text[-9:]])
            p=np.exp((scores-scores.max())/args.temperature)
            text+=ALPHABET[rng.choice(64,p=p/p.sum())]
        print(text)
    elif args.all:
        mean=m.mix(np.full((9,64),1/64))
        print(json.dumps(dict(entries=1<<60,weight_bytes=m.flat.nbytes,rms=m.rms(),mean_of_logits=float(mean.mean())),indent=2))
    else:
        i=address_for(args.text) if args.text is not None else (args.at if args.at is not None else (1<<60)-1)
        v=pieces(i)
        z=m.logits(v[:9])
        p=np.exp(z-z.max())
        print(json.dumps(dict(address=i,context=''.join(ALPHABET[n] for n in v[:9]),target=ALPHABET[v[9]],logit=m.at(i),probability=float(p[v[9]]/p.sum())),indent=2))
if __name__=='__main__':main()
