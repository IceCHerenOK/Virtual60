"""Historical algorithm excerpt; private artifact loaders and launchers excluded."""
import hashlib, json, lzma, math, struct
import numpy as np

def _tokenizer_json(data):
    # Only called after checking the hash of the entire immutable package.
    header = struct.Struct("<8sII32s")
    magic, n, size, _ = header.unpack_from(data)
    if magic != b"VTOK24\x01\x00":
        raise ValueError("Invalid tokenizer")
    raw = lzma.decompress(data[header.size:-32], memlimit=32*1024*1024)
    obj = json.loads(raw[:size])
    high = np.frombuffer(raw, "u1", 2*n, offset=size).astype(np.int32)
    low = np.frombuffer(raw, "u1", 2*n, offset=size+2*n)
    escaped = high == 255
    extra = np.frombuffer(raw, "u1", offset=size+4*n).reshape(2,-1).astype(np.int32)
    high[escaped] += extra[0] + 256*extra[1]
    left, right = (high*256+low).reshape(2,n)
    vocab = obj["model"]["vocab"]
    merges = obj["model"]["merges"]
    tokens = list(vocab)
    for rank, (i,j) in enumerate(zip(left,right), 256):
        x,y = tokens[i],tokens[j]
        merges.append(x+" "+y)
        tokens.append(x+y)
        vocab[tokens[-1]] = rank
    return json.dumps(obj,ensure_ascii=False,separators=(",",":"))


def _norm(h, weight):
    return h * (1 / np.sqrt((h*h).mean(axis=-1,keepdims=True)+np.float32(1e-5))) * weight


def _block(h, params, final):
    na,nf,qkv,out,ff,down = params
    n = len(h)
    q,k,v = (_norm(h,na) @ qkv.T).reshape(n,3,5,32).transpose(1,2,0,3)
    if final:
        # No later attention layer consumes earlier queries.
        q,h = q[:,-1:],h[-1:]
    scores = (q @ k.transpose(0,2,1))*np.float32(32**-.5)
    if not final:
        scores[:,np.triu_indices(n,1)[0],np.triu_indices(n,1)[1]] = -np.inf
    scores -= scores.max(axis=-1,keepdims=True)
    np.exp(scores,out=scores)
    scores /= scores.sum(axis=-1,keepdims=True)
    context = (scores @ v).transpose(1,0,2).reshape(len(h),160)
    h = h + context @ out.T
    a,b = np.split(_norm(h,nf) @ ff.T,2,axis=1)
    return h + ((a / (1 + np.exp(-a))) * b) @ down.T


def _pool(h, matrix):
    # Two independent 80-coordinate groups. Exclude each Gram term without division.
    x = (1 + .5*np.tanh(h)).reshape(2,10,8)
    blocks = matrix.transpose(1,3,0,2).reshape(10,8,32)
    v = (x.transpose(1,0,2) @ blocks).reshape(10,2,4,8)
    gram = (v @ v.transpose(0,1,3,2)) * .125
    left = np.ones_like(gram)
    right = np.ones_like(gram)
    for i in range(1,10):
        left[i] = left[i-1] * gram[i-1]
        right[-i-1] = right[-i] * gram[-i]
    z = (v*((left*right) @ v)).sum(axis=2)
    return (8*z/z.sum(axis=-1,keepdims=True)-1).transpose(1,0,2).reshape(160)
