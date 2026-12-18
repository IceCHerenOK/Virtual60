"""Historical algorithm excerpt; private artifact loaders and launchers excluded."""
import struct, hashlib, math, json, re
from .base24 import V, BYTE_BUDGET, np
from .model24 import CONFIG, Dictionary, Student, decode_weights, F, t
from .pack24 import HEADER, MAGIC, SECTIONS, SPEC

def _require_sha256(pin):
    if not isinstance(pin, str) or re.fullmatch(r"[0-9a-f]{64}", pin) is None:
        raise ValueError("expected_base_sha256 must be a trusted lowercase SHA-256 pin")

BASE_BYTES = 3068983


FRAME = struct.Struct("<8sII")


TAG = b"V60R244\0"


ORDERS = {"A":(1,0),"B":(65537,32771),"C":(1,0)}


CHUNK = 2048


SHAPE = (6,256,5)


SIZE = FRAME.size+BASE_BYTES+6*5*16*2+math.prod(SHAPE)*2+32


def checked_ids(ids):
    a = np.asarray(ids)
    if a.ndim!=1 or not 1<=a.size<=CHUNK or a.dtype.kind not in "iu" or a.min()<0 or a.max()>=V:
        raise ValueError("Invalid vocabulary ids")
    return a.astype(np.int64,copy=False)


def basis():
    # Five orthonormal rows of a 16-by-16 Walsh matrix. Exact FP16 constants.
    h = np.array([[.25*(-1)**((i&j).bit_count()) for j in range(16)]
                  for i in (0,1,2,4,8)],dtype="<f2")
    assert np.array_equal(h@h.T,np.eye(5))
    return np.repeat(h[None],6,axis=0)


def encode(blob, order, z, tag=TAG, *, expected_base_sha256):
    _require_sha256(expected_base_sha256)
    a,b = order
    if len(blob)!=BASE_BYTES or hashlib.sha256(blob).hexdigest()!=expected_base_sha256:
        raise ValueError("Incorrect base")
    assert math.gcd(a,V)==1 and 0<=b<V
    assert z.dtype==np.dtype("<f2") and z.shape==SHAPE and np.isfinite(z).all()
    payload = FRAME.pack(tag,a,b)+blob+basis().tobytes()+z.tobytes()
    assert len(payload)+32==SIZE<=BYTE_BUDGET//1000
    return payload+hashlib.sha256(payload).digest()


class Routing:
    """Only supplied bytes and code are needed at inference. The base is immutable."""
    tag = TAG

    def __init__(self, blob, *, expected_base_sha256):
        _require_sha256(expected_base_sha256)
        if len(blob)!=SIZE or hashlib.sha256(blob[:-32]).digest()!=blob[-32:]:
            raise ValueError("Invalid wrapper length or checksum")
        tag,self.a,self.b = FRAME.unpack_from(blob)
        if tag!=self.tag or math.gcd(self.a,V)!=1 or self.b>=V:
            raise ValueError("Invalid mapping or format")
        cut = FRAME.size+BASE_BYTES
        base = blob[FRAME.size:cut]
        if hashlib.sha256(base).hexdigest()!=expected_base_sha256 or hashlib.sha256(base[:-32]).digest()!=base[-32:]:
            raise ValueError("Incorrect base")
        magic,s,n = HEADER.unpack_from(base)
        if magic!=MAGIC or s!=1000:
            raise ValueError("Incorrect base model")
        cursor = HEADER.size+n
        self.meta = json.loads(base[HEADER.size:cursor])
        parts = {}
        for name in SECTIONS:
            end = cursor+self.meta["sizes"][name]
            parts[name],cursor = base[cursor:end],end
        if cursor+32!=len(base) or parts["spec"]!=SPEC:
            raise ValueError("Section mismatch")
        self.tbl = Dictionary(CONFIG[1000],parts["table"],parts["prior"])
        self.body = parts["weights"]
        self.u = np.frombuffer(blob,"<f2",6*5*16,cut).reshape(6,5,16).astype("f")
        self.z = np.frombuffer(blob,"<f2",math.prod(SHAPE),cut+960).reshape(SHAPE).astype("f")
        if not np.array_equal(self.u,basis()) or not np.isfinite(self.z).all():
            raise ValueError("Invalid residual")

    def route(self, ids):
        # 32-bit multiplication would overflow for some of the vocabulary.
        return (checked_ids(ids)*self.a+self.b)%V

    def lookup(self, ids):
        ids = checked_ids(ids)
        rows = self.tbl(ids).reshape(-1,6,16)
        codes = self.tbl.C[self.route(ids)]
        for g in range(6):
            rows[:,g] += self.z[g,codes[:,g]]@self.u[g]
        return rows.reshape(-1,96)

    def chunks(self):
        for i in range(0,V,CHUNK):
            ids = np.arange(i,min(i+CHUNK,V),dtype=np.int64)
            yield ids,self.route(ids)

    def project(self, y):
        # The second set of addresses and all 96-D rows are never stored in full.
        x = y.reshape(-1,6,16).transpose(1,0,2)
        main = x@self.tbl.B.astype("f").transpose(0,2,1)
        extra = (x@self.u.transpose(0,2,1))@self.z.transpose(0,2,1)
        out = np.empty((len(y),V),dtype="f")
        for ix,mapped in self.chunks():
            c0 = self.tbl.C[ix]
            c1 = self.tbl.C[mapped]
            dest = np.broadcast_to(self.tbl.bias[ix],(len(y),len(ix))).copy()
            for g in range(6):
                dest += main[g][:,c0[:,g]]
                dest += extra[g][:,c1[:,g]]
            out[:,ix] = dest
        return out


@t.inference_mode()
def logits(route, tokens, direct=False):
    net = decode_weights(Student(1000),route.body).eval()
    c = net.c
    h = t.from_numpy(route.lookup(tokens.flatten().numpy())).reshape(*tokens.shape,c.emb)
    k = t.from_numpy(route.tbl.reverse)[tokens]
    h = net.inp(h)+net.extra_in(F.embedding(k.clamp_min(0),net.codes)*(k>=0).unsqueeze(-1))+net.pos[:tokens.shape[1]]
    for layer in net.blocks:
        h = layer(h)
    h = net.features(h)
    y = (net.out(h)*(c.emb**-.5)).numpy()
    if direct:
        ref = np.empty((len(y),V),dtype="f")
        for i in range(0,V,CHUNK):
            ids = np.arange(i,min(i+CHUNK,V),dtype=np.int64)
            ref[:,i:i+CHUNK] = y@route.lookup(ids).T+route.tbl.bias[ids]
        out = t.from_numpy(ref)
    else:
        out = t.from_numpy(route.project(y))
    residual = F.linear(net.extra_out(h)*(c.rank**-.5),net.codes)
    return out.index_add_(1,t.from_numpy(route.tbl.map),residual).numpy()


def check_sharing(route):
    orig = route.tbl.C[:,0]
    for i in range(CHUNK):
        j = np.flatnonzero(orig[:i]==orig[i])
        if len(j):
            ids = np.array([j[0],i])
            mapped = orig[route.route(ids)]
            if mapped[0]!=mapped[1]:
                a,b = route.lookup(ids)[:,:16]
                if not np.array_equal(a,b):
                    return dict(ids=ids.tolist(),common=int(orig[i]),residual=mapped.tolist(),
                                max_abs=float(np.abs(a-b).max()))
    raise AssertionError("Expected distinct corrections for two rows sharing a base code")
