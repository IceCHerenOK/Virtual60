"""Historical algorithm excerpt; private artifact loaders and launchers excluded."""
from .base24 import *
from .model24 import CONFIG, Dictionary, Student, decode_weights, table_bytes
from .tok24 import decode_blob
import struct

HEADER=struct.Struct('<8sII')


MAGIC=b'V60KD24\0'


SECTIONS=('spec','tok','prior','table','weights','qa')


SPEC=b'''n 10; d 8; r 4;
X = kron(i=0..n-1,x[i]);
W = sum(j=0..r-1,kron(i=0..n-1,M[j,i])) / r;
Y = W @ X;
Z[i,k] = d * sum(a:digit_be(a,i)=k,Y[a]^2) / sum(a,Y[a]^2) - 1;
'''


def tok_from(blob):
    from tokenizers import Tokenizer
    return Tokenizer.from_str(decode_blob(blob).decode('utf-8'))


def unpack(path):
    path=Path(path)
    if path.stat().st_size>BYTE_BUDGET//10:raise ValueError('file too large')
    digest=hashlib.sha256()
    with path.open('rb') as f:
        def part(n):
            if type(n)!=int or not 1<=n<=path.stat().st_size:raise ValueError('invalid length')
            r=f.read(n)
            if len(r)!=n:raise ValueError('truncated file')
            digest.update(r)
            return r
        magic,s,n=HEADER.unpack(part(HEADER.size))
        if magic!=MAGIC or s not in CONFIG or n>8192 or path.stat().st_size>BYTE_BUDGET//s:
            raise ValueError('invalid header')
        c=CONFIG[s]
        meta=json.loads(part(n))
        if meta['config']!=c._asdict() or meta['vocab']!=V or meta['context']!=T:
            raise ValueError('wrong architecture')
        sizes=meta['sizes']
        if sizes['table']!=table_bytes(c) or sizes['prior']!=V or sizes['qa']!=64*c.emb:
            raise ValueError('wrong section sizes')
        if sum(sizes[k] for k in SECTIONS)+HEADER.size+n+32!=path.stat().st_size:
            raise ValueError('bad section boundaries')
        spec,tok,prior,raw,weights,qa=[part(sizes[k]) for k in SECTIONS]
        if f.read(33)!=digest.digest() or spec!=SPEC:raise ValueError('checksum or spec mismatch')
    return s,meta,tok_from(tok),Dictionary(c,raw,prior),weights,np.frombuffer(qa,'<f2').reshape(2,16,c.emb)


def load_file(path,device='cpu',native=False):
    s,meta,tok,tbl,weights,qa=unpack(path)
    model=decode_weights(Student(s),weights).eval().to(device)
    model.use_kron=meta['arm'] in ('kd','ce')
    model.use_mlp=meta['arm']=='mlp'
    model.bind(tbl,native=native)
    return model,tok,tbl,qa,meta
