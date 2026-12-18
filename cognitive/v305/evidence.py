"""Version-bound executable evidence for the 27-point V30.5 toy domain.

The same binary frame carries AST or table bytes, provenance, observations,
scope and checksum. Observations must come from a trusted caller; SHA-256
detects damage, not falsification by an author who can recompute it. A model
matching partial observations remains conditional/provisional. No eval, source
text, arbitrary opcodes, imports selected by data, or external-tool dispatch.
"""
from collections.abc import Iterable
from dataclasses import dataclass
from hashlib import sha256
import hmac
from itertools import islice
import os
from pathlib import Path
import re
from struct import Struct
import tempfile

from . import ast

MAGIC = b"V305"
_SCHEMA = 1
_HEADER = Struct(">4sBBBBBBBH")
_MAX_FRAME = 1024
_MAX_BODY = 256
_CHECKSUM_SIZE = 32
_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}", re.ASCII)
POINTS = tuple(ast.POINTS)
_INDEX = {p:i for i,p in enumerate(POINTS)}
_CODEC_IDS = {"ast":1, "base3":2, "uint8":3, "2bit":4}
_PRIORS = {"conditional_within_DSL":1, "provisional":2}
_STATES = {**_PRIORS, "exact_all_27":3, "refuted":4}


class EvidenceError(ValueError):
    """Stable failure status; no recovery path treats malformed bytes as facts."""
    def __init__(self,status,reason=None):
        self.status=status
        super().__init__(status if reason is None else f"{status}: {reason}")


def _require(ok,status,reason):
    if not ok:
        raise EvidenceError(status,reason)


def _label(value,status):
    _require(type(value) is str and _LABEL.fullmatch(value),status,"invalid provenance label")
    return value


def _point(x,status="invalid_observation"):
    _require(type(x) in (tuple,list) and len(x)==3
             and all(type(v) is int and 0<=v<=2 for v in x),status,"invalid ternary point")
    return tuple(x)


def _trit(v,status="invalid_observation"):
    _require(type(v) is int and 0<=v<=2,status,"expected one ternary trit")
    return v


def _rows(rows,status="invalid_observation"):
    _require(isinstance(rows,Iterable),status,"expected finite observation rows")
    by_point={}
    for i, row in enumerate(islice(iter(rows),len(POINTS)+1)):
        _require(i<len(POINTS),status,"too many observations")
        _require(type(row) in (tuple,list) and len(row)==2,status,"expected observation pair")
        point,value=_point(row[0],status),_trit(row[1],status)
        _require(point not in by_point,status,"duplicate observed point")
        by_point[point]=value
    return tuple(sorted(by_point.items()))


def _functions(codec):
    return {
        "ast":(ast.pack_ast,ast.unpack_ast),
        "base3":(ast.pack_base3,ast.unpack_base3),
        "uint8":(ast.pack_uint8,ast.unpack_uint8),
        "2bit":(ast.pack_2bit,ast.unpack_2bit),
    }[codec]


def _signature(codec, model):
    return tuple(ast.signature(model) if codec=="ast" else model)


def _decoded(codec,data):
    if codec not in _CODEC_IDS:
        raise EvidenceError("invalid_state","unknown procedure codec")
    pack,unpack=_functions(codec)
    try:
        model=unpack(data)
        signature=_signature(codec,model)
        _require(len(signature)==len(POINTS),"invalid_state","wrong domain size")
        _require(all(type(v) is int and 0<=v<=2 for v in signature),
                 "invalid_state","procedure returns a value outside F3")
        _require(pack(model)==data,"invalid_state","noncanonical procedure payload")
    except (ValueError,TypeError,OverflowError,RecursionError) as e:
        if isinstance(e,EvidenceError):
            raise
        raise EvidenceError("invalid_state","invalid procedure payload") from e
    return model,signature


def _status(prior_kind,rows,signature):
    if any(signature[_INDEX[p]]!=y for p,y in rows):
        return "refuted"
    return "exact_all_27" if len(rows)==len(POINTS) else prior_kind


@dataclass(frozen=True,slots=True)
class Readout:
    value: int | None
    status: str


@dataclass(frozen=True,slots=True)
class Procedure:
    source: str
    revision: str
    prior_kind: str
    codec: str
    status: str
    observations: tuple
    sha256: str
    artifact_bytes: int
    _data: bytes
    _model: object
    _signature: tuple

    @property
    def payload_bytes(self):
        return len(self._data)

    @property
    def signature(self):
        """For evaluator diagnostics, NOT a proved table or the query interface."""
        return self._signature

    @property
    def exact_all_27(self):
        """All actual observations present, even if they refuted the old candidate."""
        return len(self.observations)==len(POINTS)

    def query(self,point):
        point=_point(point)
        for actual,value in self.observations:
            if point==actual:
                return Readout(value,"exact_all_27" if self.exact_all_27 else "observed")
        if self.status=="refuted":
            return Readout(None,"abstain_after_refutation")
        value=ast.evaluate(self._model,point) if self.codec=="ast" else self._model[_INDEX[point]]
        return Readout(value,self.prior_kind)


def _serialize(source,revision,prior_kind,codec,data,rows):
    s=_label(source,"invalid_binding").encode("ascii")
    r=_label(revision,"invalid_binding").encode("ascii")
    _require(type(prior_kind) is str and prior_kind in _PRIORS,"invalid_state","unknown a priori status")
    _require(type(data) is bytes and 0<len(data)<=_MAX_BODY,"invalid_state","invalid payload size")
    _,values=_decoded(codec,data)
    status=_status(prior_kind,rows,values)
    header=_HEADER.pack(MAGIC,_SCHEMA,_CODEC_IDS[codec],_PRIORS[prior_kind],_STATES[status],
                        len(s),len(r),len(rows),len(data))
    pairs=bytes(v for point,y in rows for v in (_INDEX[point],y))
    body=header+s+r+pairs+data
    return body+sha256(body).digest()


def _unpack(raw,source,revision):
    _label(source,"invalid_binding")
    _label(revision,"invalid_binding")
    _require(type(raw) is bytes and _HEADER.size+_CHECKSUM_SIZE<=len(raw)<=_MAX_FRAME,
             "invalid_state","invalid frame size")
    body,digest=raw[:-_CHECKSUM_SIZE],raw[-_CHECKSUM_SIZE:]
    _require(hmac.compare_digest(digest,sha256(body).digest()),"invalid_state","checksum mismatch")
    magic,schema,cid,kid,sid,ns,nr,nrws,npay=_HEADER.unpack_from(body)
    _require(magic==MAGIC and schema==_SCHEMA,"invalid_state","unknown frame schema")
    _require(0<ns<=128 and 0<nr<=128 and nrws<=len(POINTS) and 0<npay<=_MAX_BODY
             and len(body)==_HEADER.size+ns+nr+2*nrws+npay,"invalid_state","invalid section lengths")
    pos=_HEADER.size
    try:
        actual_s=_label(body[pos:pos+ns].decode("ascii"),"invalid_state")
        pos+=ns
        actual_r=_label(body[pos:pos+nr].decode("ascii"),"invalid_state")
    except UnicodeError as e:
        raise EvidenceError("invalid_state","non-ASCII provenance") from e
    _require((source,revision)==(actual_s,actual_r),"stale","source or revision mismatch")
    pos+=nr
    rows=[]
    last=-1
    for _ in range(nrws):
        idx,val=body[pos:pos+2]
        _require(last<idx<len(POINTS) and val<3,"invalid_state","invalid or unordered evidence row")
        rows.append((POINTS[idx],val))
        pos+=2
        last=idx
    rows=tuple(rows)
    codec=next((k for k,v in _CODEC_IDS.items() if v==cid),None)
    kind=next((k for k,v in _PRIORS.items() if v==kid),None)
    _require(kind is not None,"invalid_state","unknown proof prior")
    data=body[pos:]
    model,values=_decoded(codec,data)
    if kind=="conditional_within_DSL" and codec!="ast":
        _require(values in ast.catalog(),"invalid_state","table is not expressible in the bounded DSL")
    status=_status(kind,rows,values)
    _require(_STATES[status]==sid,"invalid_state","proof status inconsistent with evidence")
    return Procedure(source,revision,kind,codec,status,rows,digest.hex(),len(raw),data,model,values)


def load(path,*,source,revision):
    """Read, verify and bind the actual bytes from disk, including codec grammar."""
    try:
        with Path(path).open("rb") as file:
            raw=file.read(_MAX_FRAME+1)
    except OSError as e:
        raise EvidenceError("invalid_state","cannot read procedure") from e
    return _unpack(raw,source,revision)


def _atomic(path, producer):
    # The lock scopes a local updater, not access control. A stale lock fails
    # closed; never remove a preexisting lock or silently mutate an old frame.
    lock=path.with_name(path.name+".lock")
    try:
        fd=os.open(lock,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    except OSError as e:
        raise EvidenceError("unavailable","procedure storage or writer unavailable") from e
    part=None
    try:
        os.close(fd)
        raw,result=producer()
        with tempfile.NamedTemporaryFile(dir=path.parent,prefix=path.name+".",
                                         suffix=".part",delete=False) as file:
            part=file.name
            file.write(raw)
            file.flush()
            os.fsync(file.fileno())
        os.replace(part,path)
        part=None
        if os.name=="posix":
            dfd=os.open(path.parent,os.O_RDONLY)
            try:
                os.fsync(dfd)
            finally:
                os.close(dfd)
        return result
    except OSError as e:
        raise EvidenceError("unavailable","could not commit procedure") from e
    finally:
        if part is not None:
            Path(part).unlink(missing_ok=True)
        lock.unlink()


def write(path,*,source,revision,prior_kind,codec,payload,observations):
    """Create exactly one new artifact. A mismatch on acquired facts is rejected."""
    path=Path(path)
    obs=_rows(observations)
    _require(type(codec) is str and codec in _CODEC_IDS,"invalid_state","unknown procedure codec")
    pack,_=_functions(codec)
    try:
        data=pack(payload)
    except (ValueError,TypeError,OverflowError,RecursionError) as e:
        raise EvidenceError("invalid_state","invalid procedure representation") from e
    raw=_serialize(source,revision,prior_kind,codec,data,obs)
    proc=_unpack(raw,source,revision)
    _require(proc.status!="refuted","contradiction","procedure disagrees with acquired evidence")
    def create():
        _require(not os.path.lexists(path),"exists","replace would discard acquired evidence")
        return raw,proc
    return _atomic(path,create)


def observe(path,*,source,revision,point,value,expected_sha256=None):
    """Commit a new measurement, preserving prior facts and revoking a bad procedure.

    A conflicting repeat for an already observed input indicates drift/invalid
    evidence, not a basis to rewrite history under the same token/revision.
    Callers comparing distinct revisions must create distinct artifacts.
    """
    path=Path(path)
    x,y=_point(point),_trit(value)
    def extend():
        proc=load(path,source=source,revision=revision)
        if expected_sha256 is not None:
            _require(expected_sha256==proc.sha256,"stale","receipt does not match artifact")
        existing=dict(proc.observations)
        _require(x not in existing,"already_observed" if existing.get(x)==y else "contradiction",
                 "cannot replace an acquired point within the same revision")
        rows=_rows(proc.observations+((x,y),))
        raw=_serialize(source,revision,proc.prior_kind,proc.codec,proc._data,rows)
        return raw,_unpack(raw,source,revision)
    return _atomic(path,extend)
