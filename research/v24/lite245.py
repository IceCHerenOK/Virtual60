"""Historical CPU decoder; caller must supply a trusted base SHA-256 pin."""
import hashlib, json, lzma, math, struct, re, time
import numpy as np
from tokenizers import Tokenizer

def _require_sha256(pin):
    if not isinstance(pin, str) or re.fullmatch(r"[0-9a-f]{64}", pin) is None:
        raise ValueError("expected_base_sha256 must be a trusted lowercase SHA-256 pin")

V, T, CHUNK = 151936, 128, 2048


SIZE, BASE_BYTES = 3085351, 3068983


ARMS = "CGWRJ"


R_SEEDS = (24501,24502,24503)


def _unpack(blob, *, expected_base_sha256):
    _require_sha256(expected_base_sha256)
    tag,mode,seed = struct.unpack_from("<8sII",blob)
    if tag != b"V60D245\0" or mode >= len(ARMS):
        raise ValueError("Invalid V24.5 header")
    arm = ARMS[mode]
    if seed not in (R_SEEDS if arm=="R" else (0,)):
        raise ValueError("Invalid basis seed")
    if hashlib.sha256(blob[:-32]).digest() != bytes(blob[-32:]):
        raise ValueError("Invalid package SHA-256")
    base = blob[16:16+BASE_BYTES]
    if hashlib.sha256(base).hexdigest() != expected_base_sha256:
        raise ValueError("Unexpected base model")
    u = np.frombuffer(blob,"<f2",480,16+BASE_BYTES).astype("f").reshape(6,5,16)
    z = np.frombuffer(blob,"<f2",7680,16+BASE_BYTES+960).astype("f").reshape(6,256,5)
    if not (np.isfinite(u).all() and np.isfinite(z).all()):
        raise ValueError("Nonfinite basis or coefficients")
    ud = u.astype("f8")
    if np.max(np.abs(ud @ ud.transpose(0,2,1) - np.eye(5))) > .002:
        raise ValueError("Basis is not orthonormal")
    if arm in ("W","C"):
        signs = np.array([0,1,2,4,8])[:,None] & np.arange(16)
        if not (u == np.where(signs,-.25,.25)).all():
            raise ValueError("Expected Walsh basis")
    if arm=="C" and z.any():
        raise ValueError("Control requires zero coefficients")
    if arm=="R":
        rng = np.random.Generator(np.random.PCG64(seed))
        q,r = np.linalg.qr(rng.standard_normal((6,16,5)))
        signs = np.sign(r.diagonal(axis1=1,axis2=2))
        expected = (q * signs[:,None,:]).transpose(0,2,1).astype("<f2")
        if not np.array_equal(u,expected):
            raise ValueError("Random basis does not match seed")
    return arm, mode, seed, base, u, z


def _tokenizer_json(data):
    # Only called after checking the hash of the immutable base.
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


class Decoder:
    def __init__(self, blob_bytes, *, expected_base_sha256):
        if not isinstance(blob_bytes, (bytes,bytearray)) or len(blob_bytes) != SIZE:
            raise ValueError("Invalid package size")
        blob = memoryview(bytes(blob_bytes))
        self.arm,self.mode,self.seed_basis,base,self.u,self.z = _unpack(blob, expected_base_sha256=expected_base_sha256)
        _,_,length = struct.unpack_from("<8sII",base)
        sizes = json.loads(bytes(base[16:16+length]))["sizes"]
        cur = 16+length+sizes["spec"]
        self.tok = Tokenizer.from_str(_tokenizer_json(base[cur:cur+sizes["tok"]]))
        cur += sizes["tok"]
        self.prior = np.frombuffer(base,"u1",V,cur)
        cur += sizes["prior"]
        self.codes = np.frombuffer(base,"u1",V*6,cur).reshape(V,6)
        self.centers = np.frombuffer(base,"<f2",6*256*16,cur+6*V).astype("f").reshape(6,256,16)
        cur += sizes["table"]
        w = np.frombuffer(base,"<f2",sizes["weights"]//2,cur).astype("f")
        def part(offset,*shape):
            return w[offset:offset+math.prod(shape)].reshape(shape)
        self.frequent = part(0,1024,24)
        self.pos = part(24576,128,160)
        self.n1,self.n2 = part(45056,160),part(45216,160)
        self.matrix,self.gate = part(45376,4,10,8,8),part(47936,160)
        self.inp,self.extra_in = part(48096,160,96),part(63456,160,24)
        self.blocks = [(part(i,160),part(i+160,160),part(i+320,480,160),
                        part(i+77120,160,160),part(i+102720,896,160),part(i+246080,160,448))
                       for i in (67296,385056)]
        self.out,self.extra_out = part(702816,96,160),part(718176,24,160)
        self.top = np.argsort(255-self.prior,kind="stable")[:1024].copy()
        self.rank = {int(token):i for i,token in enumerate(self.top)}

    def _lookup(self,ids):
        x = self.centers[np.arange(6),self.codes[ids]]
        for g in range(6):
            x[:,g] += self.z[g,self.codes[ids,g]] @ self.u[g]
        return x.reshape(len(ids),96)

    def _project(self,h):
        y = ((h @ self.out.T)*np.float32(96**-.5)).reshape(6,1,16)
        base = (y @ self.centers.transpose(0,2,1))[:,0]
        update = ((y @ self.u.transpose(0,2,1)) @ self.z.transpose(0,2,1))[:,0]
        scores = self.prior.astype("f")/16
        for start in range(0,V,CHUNK):
            buf = scores[start:start+CHUNK]
            codes = self.codes[start:start+CHUNK]
            for g in range(6):
                buf += base[g,codes[:,g]]
                buf += update[g,codes[:,g]]
        scores[self.top] += self.frequent @ ((self.extra_out @ h)*np.float32(24**-.5))
        return scores

    def last_logits(self,ids):
        ids = np.asarray(ids)
        if (ids.ndim!=1 or not 1<=len(ids)<=T or ids.dtype.kind not in "iu"
                or ids.min()<0 or ids.max()>=V):
            raise ValueError("Expected 1..128 vocabulary IDs in [0,151936)")
        ids = ids.astype(np.int64,copy=False)
        x = self._lookup(ids)
        ranks = np.array([self.rank.get(int(i),-1) for i in ids])
        extra = self.frequent[ranks]*(ranks>=0)[:,None]
        h = x @ self.inp.T + extra @ self.extra_in.T + self.pos[:len(ids)]
        h = _block(h,self.blocks[0],False)
        h = _block(h,self.blocks[1],True)[0]
        h = _norm(h,self.n1)
        h = _norm(h+self.gate*_pool(h,self.matrix),self.n2)
        logits = self._project(h)
        if not np.isfinite(logits).all():
            raise ArithmeticError("Nonfinite logits")
        return logits

    def generate(self,prompt,count=8,seed=24,temperature=.8):
        if not prompt.strip() or not 1<=count<=4096 or not 0<=seed<2**63:
            raise ValueError("Expected nonempty prompt, count 1..4096 and unsigned 63-bit seed")
        if not (temperature==0 or 1e-5<=temperature<=10):
            raise ValueError("Invalid temperature")
        start = time.perf_counter()
        ids = self.tok.encode(prompt,add_special_tokens=False).ids[-T:]
        context = len(ids)
        end = self.tok.token_to_id("<|endoftext|>")
        rng = np.random.default_rng(seed)
        tokens,times = [],[]
        for _ in range(count):
            scores = self.last_logits(ids)[:end+1]
            if temperature==0:
                token = int(scores.argmax())
            else:
                candidates = np.argpartition(scores,-40)[-40:]
                p = scores[candidates].astype("f8")
                p = np.exp((p-p.max())/temperature)
                token = int(rng.choice(candidates,p=p/p.sum()))
            now = time.perf_counter()
            times.append(1000*(now-start))
            if token==end:
                break
            tokens.append(token)
            ids = (ids+[token])[-T:]
            start = now
        return dict(context=context,continuation=self.tok.decode(tokens),tokens=tokens,stop=token==end,
                    seed=seed,temperature=temperature,first_token_ms=times[0],next_token_ms=times[1:],
                    next_mean_ms=sum(times[1:])/(len(times)-1) if len(times)>1 else None)
