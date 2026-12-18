"""Versioned compact JSON store for a bounded, ordered V31-A proof DAG.

A leaf stores only a small F3 AST, other nodes have two earlier proof
references. Facts belong to individual proofs, not to all similar code.
Tombstoned proofs and all descendants are unusable as learned primitives;
their actual facts are retained. The SHA-256 envelope detects corruption,
not falsification or rollback by someone able to replace the entire file.
"""
from hashlib import sha256
import hmac
from itertools import product
import json
import os
from pathlib import Path
import re
import stat
import tempfile

SCHEMA="virtual60.v31a.proof-dag/1"
MAX_RECORDS=4096
MAX_FRAME_BYTES=4*1024*1024
POINTS=tuple(product(range(3),repeat=3))
_FIELDS={"id","kind","deps","ast","facts","revoked","source","version"}
_ID=re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,31}",re.ASCII)
_HASH=re.compile(r"[0-9a-f]{64}",re.ASCII)
_REPARSE=getattr(stat,"FILE_ATTRIBUTE_REPARSE_POINT",0x400)


class StoreError(ValueError):
    def __init__(self,status,reason):
        self.status=status
        super().__init__(f"{status}: {reason}")


def _require(ok,reason,status="invalid"):
    if not ok:
        raise StoreError(status,reason)


def _identity(value,field):
    _require(type(value) is str and _ID.fullmatch(value),f"invalid {field}")
    return value


def _label(value,field):
    _require(type(value) is str and 1<=len(value)<=128 and value==value.strip()
             and value.isprintable(),f"invalid {field}")
    return value


def _tree(value):
    count=0
    def visit(node):
        nonlocal count
        count+=1
        _require(count<=7,"leaf AST exceeds seven nodes")
        if type(node) is int and 0<=node<=5:
            return node
        _require(type(node) is list and len(node)==3 and type(node[0]) is int
                 and node[0] in (6,7),"invalid leaf AST opcode or shape")
        return [node[0],visit(node[1]),visit(node[2])]
    return visit(value)


def _run(tree,x):
    if type(tree) is int:
        return tree if tree<3 else x[tree-3]
    op,lhs,rhs=tree
    a,b=_run(lhs,x),_run(rhs,x)
    return (a+b if op==6 else a*b)%3


def _fact(raw):
    _require(type(raw) is list and len(raw)==2,"expected [index,trit] fact")
    idx,trit=raw
    _require(type(idx) is int and 0<=idx<len(POINTS) and type(trit) is int and 0<=trit<=2,
             "invalid fact coordinate or trit")
    return [idx,trit]


def _canonical(records):
    _require(type(records) is list and len(records)<=MAX_RECORDS,"expected bounded record list")
    known={}
    out=[]
    for row in records:
        _require(type(row) is dict and set(row) in (_FIELDS,_FIELDS|{"fault"}),
                 "unexpected proof record fields")
        ident=_identity(row["id"],"record id")
        _require(ident not in known,"duplicate record id")
        kind,deps=row["kind"],row["deps"]
        _require(type(kind) is str and kind in ("leaf","add","mul"),"invalid operation kind")
        _require(type(deps) is list and len(deps)==(0 if kind=="leaf" else 2),
                 "wrong number of dependencies")
        edges=[_identity(dep,"dependency id") for dep in deps]
        _require(all(dep in known for dep in edges),"dependency must name an earlier proof")
        if kind=="leaf":
            tree=_tree(row["ast"])
            signature=tuple(_run(tree,x) for x in POINTS)
        else:
            _require(row["ast"] is None,"composite must reference proofs, not embed an AST")
            tree=None
            a,b=(known[dep] for dep in edges)
            signature=tuple((p+q if kind=="add" else p*q)%3 for p,q in zip(a,b))
        _require(type(row["revoked"]) is bool,"revoked must be boolean")
        revoked=row["revoked"]
        _require(type(row["facts"]) is list and len(row["facts"])<=len(POINTS),
                 "expected bounded fact list")
        facts=sorted(_fact(f) for f in row["facts"])
        _require(len({k for k,_ in facts})==len(facts),"duplicate measured input")
        mismatches=[f for f in facts if signature[f[0]]!=f[1]]
        _require(not mismatches or revoked,"contradictory fact requires revocation")
        fixed={"id":ident,"kind":kind,"deps":edges,"ast":tree,"facts":facts,
               "revoked":revoked,"source":_label(row["source"],"source"),
               "version":_label(row["version"],"version")}
        if "fault" in row:
            fault=_fact(row["fault"])
            _require(revoked and fault in mismatches,"fault must be a retained contradictory measurement")
            fixed["fault"]=fault
        known[ident]=signature
        out.append(fixed)
    return out


def _json(obj):
    return json.dumps(obj,sort_keys=True,ensure_ascii=True,allow_nan=False,
                      separators=(",",":")).encode("ascii")


def _frame(records):
    payload={"schema":SCHEMA,"records":records}
    dig=sha256(_json(payload)).hexdigest()
    data=_json({"payload":payload,"sha256":dig})
    _require(len(data)<=MAX_FRAME_BYTES,"snapshot exceeds physical byte limit")
    return data,dig


def encode(records):
    """Return canonical physical bytes, including the checksum envelope."""
    return _frame(_canonical(records))[0]


def digest(records):
    """Canonical payload identity, also present in the physical checksum field."""
    return _frame(_canonical(records))[1]


def blocked(records):
    """Return all explicitly revoked or transitively dependent proof IDs."""
    unusable=set()
    for r in _canonical(records):
        if r["revoked"] or any(dep in unusable for dep in r["deps"]):
            unusable.add(r["id"])
    return unusable


def _distinct(pairs):
    out={}
    for label,value in pairs:
        _require(label not in out,"duplicate JSON key")
        out[label]=value
    return out


def _nonfinite(_):
    raise StoreError("invalid","numeric literal outside JSON grammar")


def _read(path):
    try:
        s=path.lstat()
        _require(stat.S_ISREG(s.st_mode) and not stat.S_ISLNK(s.st_mode)
                 and not (getattr(s,"st_file_attributes",0)&_REPARSE),
                 "snapshot must be a regular, nonredirected file")
        with path.open("rb") as f:
            raw=f.read(MAX_FRAME_BYTES+1)
    except OSError as exc:
        raise StoreError("unavailable","cannot read snapshot") from exc
    _require(0<len(raw)<=MAX_FRAME_BYTES,"invalid snapshot size")
    try:
        envelope=json.loads(raw.decode("ascii"),object_pairs_hook=_distinct,parse_constant=_nonfinite)
        _require(type(envelope) is dict and set(envelope)=={"payload","sha256"},"invalid frame")
        payload=envelope["payload"]
        _require(type(payload) is dict and set(payload)=={"schema","records"}
                 and payload["schema"]==SCHEMA,"unsupported frame schema")
        claimed=envelope["sha256"]
        _require(type(claimed) is str and _HASH.fullmatch(claimed)
                 and hmac.compare_digest(claimed,sha256(_json(payload)).hexdigest()),
                 "checksum mismatch")
        rec=_canonical(payload["records"])
        encoded,computed=_frame(rec)
        _require(encoded==raw,"noncanonical frame")
        return rec,computed
    except (UnicodeError,ValueError,TypeError,RecursionError) as exc:
        if isinstance(exc,StoreError):
            raise
        raise StoreError("invalid","malformed snapshot") from exc


def load(path):
    """Validate identities, evidence and dependency closure from actual stored bytes."""
    return _read(Path(path))[0]


def _append_only(before,after):
    _require(len(after)>=len(before),"cannot remove existing proof IDs","history")
    for old,new in zip(before,after):
        for field in ("id","kind","deps","ast","source","version"):
            _require(old[field]==new[field],f"cannot change existing {field}","history")
        new_rows=dict(new["facts"])
        _require(all(new_rows.get(i)==v for i,v in old["facts"]),
                 "cannot erase or rewrite a measured fact","history")
        _require(not old["revoked"] or new["revoked"],"cannot clear a tombstone","history")
        _require("fault" not in old or old["fault"]==new.get("fault"),
                 "cannot erase or rewrite a recorded counterexample","history")


def save(path,records,*,expected_digest=None):
    """Atomic replacement under local writer lock, never rewriting existing proofs/facts."""
    current=_canonical(records)
    data,new_digest=_frame(current)
    if expected_digest is not None:
        _require(type(expected_digest) is str and _HASH.fullmatch(expected_digest),
                 "invalid expected snapshot identity","stale")
    path=Path(path)
    lock=path.with_name(path.name+".lock")
    try:
        fd=os.open(lock,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    except OSError as exc:
        raise StoreError("unavailable","snapshot writer busy or unavailable") from exc
    temporary=None
    try:
        os.close(fd)
        if os.path.lexists(path):
            previous,old_digest=_read(path)
            _require(expected_digest is None or old_digest==expected_digest,
                     "snapshot changed since receipt","stale")
            _append_only(previous,current)
        else:
            _require(expected_digest is None,"missing snapshot from expected receipt","stale")
        with tempfile.NamedTemporaryFile(dir=path.parent,prefix=path.name+".",
                                         suffix=".part",delete=False) as f:
            temporary=f.name
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary,path)
        temporary=None
        if os.name=="posix":
            dfd=os.open(path.parent,os.O_RDONLY)
            try:
                os.fsync(dfd)
            finally:
                os.close(dfd)
        return new_digest
    except OSError as exc:
        raise StoreError("unavailable","could not commit snapshot") from exc
    finally:
        if temporary is not None:
            Path(temporary).unlink(missing_ok=True)
        lock.unlink()
