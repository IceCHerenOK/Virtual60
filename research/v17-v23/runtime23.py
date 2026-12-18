"""Portable NumPy inference for the V23 checkpoint. No GPU or training corpus needed."""
from pathlib import Path
import argparse,hashlib,json,math
import numpy as np
import lang23

BASE=Path(__file__).resolve().parent/'v23'
SPEC=BASE/'specs'
ALPHABET=json.loads((SPEC/'alphabet.json').read_bytes())
if len(ALPHABET)!=64 or len(set(ALPHABET))!=64:raise ValueError('bad alphabet')

def operator_stats(M):
    """Second and fourth singular-value moments of a sum of Kronecker products."""
    m=np.asarray(M,dtype=np.float64)
    if m.ndim!=4 or m.shape[2]!=m.shape[3] or not np.isfinite(m).all():raise ValueError('bad factors')
    r,n,d,_=m.shape
    gram=np.einsum('aijk,bijk->iab',m,m)
    second=math.fsum(gram.prod(0).flat)/r**2
    # W.T @ W is itself a sum of r*r products with local blocks M_a.T @ M_b.
    c=(m[:,None].swapaxes(-2,-1)@m[None]).reshape(r*r,n,d,d)
    pairs=np.einsum('aijk,bijk->iab',c,c)
    fourth=math.fsum(pairs.prod(0).flat)/r**4
    if not (second>0 and fourth>0):raise ValueError('zero or unresolved operator')
    return dict(rows=d**n,entries=d**(2*n),stored_floats=m.size,
                frobenius_squared=second,sigma_fourth_sum=fourth,
                participation_ratio=second**2/fourth,identity_participation=d**n)

def sigmoid(x):
    return np.exp(-np.logaddexp(0.,-x))

class Model:
    def __init__(self,seed=0,program=None,folder=BASE/'main'):
        if type(seed) is not int or not 0<=seed<=999:raise ValueError('bad seed')
        f=Path(folder)/f'kron_{seed}.bin'
        raw=f.read_bytes()
        meta=json.loads(f.with_suffix('.json').read_bytes())
        self.sha=hashlib.sha256(raw).hexdigest()
        if meta['kind']!='kron' or meta['seed']!=seed or meta['sha']!=self.sha:
            raise ValueError(f'not a matching V23 weight file: {f.name}')
        self.plan=lang23.parse((Path(program) if program else SPEC/'kron.v60').read_text(encoding='utf-8-sig'))
        if self.plan!=lang23.Plan():raise ValueError('checkpoint geometry does not match program')
        w=np.frombuffer(raw,'<f4').astype(np.float64)
        if w.size!=40736 or not np.isfinite(w).all():raise ValueError('invalid weights')
        self.nbytes=len(raw)
        self.M,self.emb,self.ih,self.hh,self.bi,self.bh,self.head=[
            chunk.reshape(shape) for chunk,shape in zip(
                np.split(w,[2560,5376,15936,35136,35376,35616]),
                [(4,10,8,8),(64,44),(240,44),(240,80),(240,),(240,),(64,80)],strict=True)]
    def hidden(self,context):
        if len(context)!=9 or set(context)-set(ALPHABET):raise ValueError('expected nine known characters')
        h=np.zeros(80)
        for ch in context:
            ir,iz,inn=np.split(self.ih@self.emb[ALPHABET.index(ch)]+self.bi,3)
            hr,hz,hn=np.split(self.hh@h+self.bh,3)
            new=np.tanh(inn+sigmoid(ir+hr)*hn)
            h=new+sigmoid(iz+hz)*(h-new)
        return h
    def factors(self,context):
        return self.plan.apply(self.M,1+self.hidden(context).reshape(10,8))
    def logits(self,context):
        return self.head@self.plan.pool(self.factors(context)).ravel()
    def predict(self,context):
        z=self.logits(context)
        p=np.exp(z-z.max())
        return p/p.sum()
    def generate(self,prompt,count,seed=0):
        if len(prompt)<9 or set(prompt)-set(ALPHABET) or not 0<=count<=4096:raise ValueError('invalid prompt or length')
        rng=np.random.default_rng(seed)
        for _ in range(count):
            prompt+=ALPHABET[rng.choice(64,p=self.predict(prompt[-9:]))]
        return prompt

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--program',type=Path)
    p.add_argument('--context',default='To be, or')
    p.add_argument('--row',type=int,default=0)
    p.add_argument('--at',type=int,default=(1<<60)-1)
    p.add_argument('--generate',type=int,metavar='COUNT')
    args=p.parse_args()
    try:
        m=Model(args.seed,args.program)
        if args.generate is not None:
            print(m.generate(args.context,args.generate,args.seed))
            return
        f=m.factors(args.context)
        probs=m.predict(args.context)
        result=dict(model_bytes=m.nbytes,operator_bytes=m.M.size*4,operator=operator_stats(m.M),
                    address=args.at,weight=m.plan.at(m.M,args.at),context=args.context,
                    output_index=args.row,output=m.plan.y_at(f,args.row),squared_norm=m.plan.norm2(f),
                    top5={ALPHABET[i]:float(probs[i]) for i in np.argsort(-probs)[:5]})
        print(json.dumps(result,indent=2,allow_nan=False))
    except (ValueError,FileNotFoundError) as err:p.error(str(err))
if __name__=='__main__':main()
