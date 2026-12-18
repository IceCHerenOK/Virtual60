"""Workshop B.0 scoped receipt storage and equally informed semantic replay.

Inputs are public observations and the finite typed Box grammar, never the
hidden handle map. An exact historic lookup and a conditional prediction are
different operations. Scope digests bind declared revisions; they cannot
reveal silent drift without a new observation. Checksum is local integrity,
not authentication or protection against rollback of a complete old file.
"""
from collections.abc import Mapping
from functools import lru_cache
from hashlib import sha256
import hmac
from itertools import islice
import json
import os
from pathlib import Path
import re
import stat
import tempfile

from .world import Box, Rule, RULES, HANDLES, apply_rule

SCHEMA="virtual60.workshop-b0.receipts/1"
MAX_ROWS=4096
MAX_BYTES=2*1024*1024
_HASH=re.compile(r"[0-9a-f]{64}",re.ASCII)
_BASES=tuple(sorted({(r.kind,r.axis) for r in RULES}))
_BASE_BIT={base:1<<i for i,base in enumerate(_BASES)}
_REPARSE=getattr(stat,"FILE_ATTRIBUTE_REPARSE_POINT",0x400)


class MemoryError(ValueError):
    def __init__(self,status,reason):
        self.status=status
        super().__init__(f"{status}: {reason}")


def _require(ok,why,status="invalid"):
    if not ok:
        raise MemoryError(status,why)


def _json(obj):
    return json.dumps(obj,sort_keys=True,ensure_ascii=True,allow_nan=False,
                      separators=(",",":")).encode("ascii")


def _scope(scope):
    _require(isinstance(scope,Mapping) and set(scope)=={"workspace","revision"},
             "expected public workspace and revision","invalid_scope")
    out={}
    for field in ("workspace","revision"):
        val=scope[field]
        _require(type(val) is str and 1<=len(val)<=128 and val==val.strip()
                 and val.isprintable(),"invalid scope label","invalid_scope")
        out[field]=val
    return out


def _handle(h):
    _require(type(h) is str and h in HANDLES,"unknown opaque handle")
    return h


def _dir(direction):
    _require(type(direction) is int and direction in (-1,1),"direction must be -1 or +1")
    return direction


def _box(box):
    _require(type(box) is Box,"expected public Box")
    return box


def _wire_box(box):
    if box is None:
        return None
    b=_box(box)
    return [b.center,b.half,b.orientation]


def _decode_box(record):
    _require(type(record) is list and len(record)==3
             and all(type(x) is list and len(x)==3 for x in record),"invalid box representation")
    try:
        return Box(*(tuple(x) for x in record))
    except ValueError as exc:
        raise MemoryError("invalid","box outside public grammar") from exc


def _row(row):
    _require(type(row) in (tuple,list) and len(row)==4,"expected handle/box/direction/result")
    handle,box,direction,result=row
    return (_handle(handle),_box(box),_dir(direction),None if result is None else _box(result))


def _rows(rows):
    try:
        packed=tuple(_row(r) for r in islice(iter(rows),MAX_ROWS+1))
    except TypeError as exc:
        raise MemoryError("invalid","expected iterable observed receipts") from exc
    _require(len(packed)<=MAX_ROWS,"too many observed receipts")
    return packed


def _revoked(handles):
    _require(type(handles) in (list,tuple,set,frozenset) and len(handles)<=len(HANDLES),
             "invalid revoked handle set")
    checked=frozenset(_handle(h) for h in handles)
    _require(len(checked)==len(handles),"duplicate revoked handle")
    return checked


class EvidenceRows(tuple):
    """Immutable transition sequence with separately retained revocation metadata."""
    def __new__(cls,rows,*,revoked=(),scope=None,digest=None):
        instance=super().__new__(cls,rows)
        object.__setattr__(instance,"revoked",_revoked(revoked))
        object.__setattr__(instance,"scope",None if scope is None else
                           (_scope(scope)["workspace"],_scope(scope)["revision"]))
        object.__setattr__(instance,"digest",digest)
        return instance

    def __setattr__(self,key,value):
        raise AttributeError("loaded receipt metadata is immutable")


def state_fingerprint(scope,box):
    """Canonical identity of this public state, not the hidden tool mapping."""
    return sha256(_json([SCHEMA,_scope(scope),_wire_box(_box(box))])).hexdigest()


def _frame(scope,rows,revoked):
    payload={"schema":SCHEMA,"scope":scope,"revoked":sorted(revoked),
             "rows":[[h,_wire_box(b),d,_wire_box(y)] for h,b,d,y in rows]}
    signed=sha256(_json(payload)).hexdigest()
    raw=_json({"payload":payload,"sha256":signed})
    _require(len(raw)<=MAX_BYTES,"receipt artifact exceeds byte bound")
    return raw,signed


def _distinct(pairs):
    out={}
    for k,v in pairs:
        _require(k not in out,"duplicate JSON key")
        out[k]=v
    return out


def _nonfinite(_):
    raise MemoryError("invalid","nonfinite JSON value")


def load(path,*,expected_scope=None):
    """Return canonical public scope and all rows; optionally pin current scope."""
    expected=None if expected_scope is None else _scope(expected_scope)
    path=Path(path)
    try:
        s=path.lstat()
        _require(stat.S_ISREG(s.st_mode) and not stat.S_ISLNK(s.st_mode)
                 and not (getattr(s,"st_file_attributes",0)&_REPARSE),
                 "receipt artifact must be a regular, nonredirected file")
        with path.open("rb") as f:
            raw=f.read(MAX_BYTES+1)
    except OSError as exc:
        raise MemoryError("unavailable","cannot read receipt artifact") from exc
    _require(0<len(raw)<=MAX_BYTES,"invalid receipt artifact size")
    try:
        obj=json.loads(raw.decode("ascii"),object_pairs_hook=_distinct,parse_constant=_nonfinite)
        _require(type(obj) is dict and set(obj)=={"payload","sha256"},"invalid frame")
        p,obj_hash=obj["payload"],obj["sha256"]
        _require(type(p) is dict and set(p)=={"schema","scope","rows","revoked"}
                 and p["schema"]==SCHEMA,"unexpected receipt schema")
        _require(type(obj_hash) is str and _HASH.fullmatch(obj_hash)
                 and hmac.compare_digest(obj_hash,sha256(_json(p)).hexdigest()),"receipt checksum mismatch")
        scope=_scope(p["scope"])
        _require(expected is None or expected==scope,"declared scope/revision changed","stale")
        _require(type(p["rows"]) is list and len(p["rows"])<=MAX_ROWS,"invalid receipt list")
        rows=[]
        for r in p["rows"]:
            _require(type(r) is list and len(r)==4,"invalid serialized row")
            rows.append(_row((r[0],_decode_box(r[1]),r[2],None if r[3] is None else _decode_box(r[3]))))
        revoked=_revoked(p["revoked"])
        _require(_frame(scope,rows,revoked)[0]==raw,"noncanonical receipt artifact")
        return scope,EvidenceRows(rows,revoked=revoked,scope=scope,digest=obj_hash)
    except (ValueError,TypeError,UnicodeError,RecursionError) as exc:
        if isinstance(exc,MemoryError):
            raise
        raise MemoryError("invalid","malformed receipt artifact") from exc


def save(path,scope,rows,*,revoked=None,expected_digest=None):
    """Append-only atomic snapshot. A declared new revision needs its own path."""
    pinned=_scope(scope)
    stored_rows=_rows(rows)
    explicit=None if revoked is None else _revoked(revoked)
    attached=getattr(rows,"revoked",frozenset())
    _require(getattr(rows,"scope",None) in (None,(pinned["workspace"],pinned["revision"])),
             "receipt metadata belongs to another scope","stale")
    if expected_digest is not None:
        _require(type(expected_digest) is str and _HASH.fullmatch(expected_digest),
                 "invalid expected receipt identity","stale")
    path=Path(path)
    lock=path.with_name(path.name+".lock")
    try:
        fd=os.open(lock,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    except OSError as exc:
        raise MemoryError("unavailable","receipt writer busy or unavailable") from exc
    tmp=None
    try:
        os.close(fd)
        old_revoked=frozenset()
        if os.path.lexists(path):
            _,old=load(path,expected_scope=pinned)
            _require(expected_digest is None or expected_digest==old.digest,
                     "snapshot changed since receipt","stale")
            _require(stored_rows[:len(old)]==old,"cannot erase, reorder or rewrite measured rows","history")
            old_revoked=old.revoked
        else:
            _require(expected_digest is None,"expected prior receipt artifact is missing","stale")
        final_revoked=(old_revoked|attached) if explicit is None else explicit
        _require((old_revoked|attached)<=final_revoked,"cannot clear a tombstone","history")
        raw,digest=_frame(pinned,stored_rows,final_revoked)
        with tempfile.NamedTemporaryFile(dir=path.parent,prefix=path.name+".",
                                         suffix=".part",delete=False) as f:
            tmp=f.name
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp,path)
        tmp=None
        if os.name=="posix":
            dfd=os.open(path.parent,os.O_RDONLY)
            try:
                os.fsync(dfd)
            finally:
                os.close(dfd)
        return digest
    except OSError as exc:
        raise MemoryError("unavailable","could not commit receipts") from exc
    finally:
        if tmp is not None:
            Path(tmp).unlink(missing_ok=True)
        lock.unlink()


def revoke(path,handle,*,expected_scope=None):
    """Permanently tombstone one inference scope without erasing any receipt."""
    scope,rows=load(path,expected_scope=expected_scope)
    return save(path,scope,rows,revoked=rows.revoked|{_handle(handle)},expected_digest=rows.digest)


def predict_exact(rows,handle,box,direction):
    """Historical observed-transition cache; never searches new states."""
    h=_handle(handle)
    x,d=_box(box),_dir(direction)
    if h in getattr(rows,"revoked",()):
        return False,None
    outcomes={y for a,b,n,y in _rows(rows) if (a,b,n)==(h,x,d)}
    return (True,next(iter(outcomes))) if len(outcomes)==1 else (False,None)


def _matching_support(domains,ledger):
    """All base edges that belong to some perfect matching (bitmask DP)."""
    masks=tuple(sum({_BASE_BIT[(rule.kind,rule.axis)] for rule in domains[h]}) for h in HANDLES)
    n=len(masks)
    queries=0

    @lru_cache(maxsize=None)
    def finish(level,used):
        nonlocal queries
        queries+=1
        if level==n:
            return True
        options=masks[level]&~used
        while options:
            bit=options&-options
            options^=bit
            if finish(level+1,used|bit):
                return True
        return False

    allowed=[0]*n
    reached={0} if finish(0,0) else set()
    for level,mask in enumerate(masks):
        nxt=set()
        for prior in reached:
            options=mask&~prior
            while options:
                bit=options&-options
                options^=bit
                if finish(level+1,prior|bit):
                    allowed[level]|=bit
                    nxt.add(prior|bit)
        reached=nxt
    if ledger is not None:
        ledger["matching_states"]=ledger.get("matching_states",0)+queries
    return dict(zip(HANDLES,allowed))


def cached_domains(rows,*,bijection=True,ledger=None):
    """Replay once, then retain only globally viable rule candidates per handle.

    An invalidated handle is unavailable, not evidence for the other handles:
    its base slots remain unknown during the matching pass. If the remaining
    trustworthy rows do not admit a global matching, all conditional
    bijection-based predictions are refused.
    """
    _require(type(bijection) is bool,"bijection must be boolean")
    obs=_rows(rows)
    denied=set(getattr(rows,"revoked",()))
    domains={h:RULES for h in HANDLES}
    checks=0
    for h,box,direction,result in obs:
        if h in denied:
            continue
        compatible=[]
        for rule in domains[h]:
            checks+=1
            if apply_rule(box,rule,direction)==result:
                compatible.append(rule)
        if compatible:
            domains[h]=tuple(compatible)
        else:
            denied.add(h)
            domains[h]=RULES
    if ledger is not None:
        ledger["receipts_replayed"]=ledger.get("receipts_replayed",0)+len(obs)
        ledger["compatibility_calls"]=ledger.get("compatibility_calls",0)+checks
        ledger["oracle_calls"]=ledger.get("oracle_calls",0)
    if bijection:
        supported=_matching_support(domains,ledger)
        domains={h:tuple(rule for rule in rules if supported[h]&_BASE_BIT[(rule.kind,rule.axis)])
                 for h,rules in domains.items()}
    for h in denied:
        domains[h]=()
    return domains


def predict_cache(rows,handle,box,direction):
    """Use a prepared domain map or replay raw history for a pure forecast.

    The first item is unanimity; None is a valid predicted blocked action only
    when unanimity is True. This function generates no evidence.
    """
    h,x,d=_handle(handle),_box(box),_dir(direction)
    domains=rows if isinstance(rows,Mapping) else cached_domains(rows)
    active=domains[h]
    _require(type(active) is tuple and all(type(rule) is Rule for rule in active),"invalid replay domain")
    if not active:
        return False,None
    y=apply_rule(x,active[0],d)
    if all(apply_rule(x,rule,d)==y for rule in active[1:]):
        return True,y
    return False,None
