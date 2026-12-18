"""V32 synthetic public source-bank persistence, independent of any model.

Strictly bounded public event rows and case scopes are checksummed before a
reader may use them. Chronological event order is preserved. The bank does
not choose an answer, filter intentional cross-scope distractors within a
case, or grant access to any neighbouring case by a partial ID.
"""
from hashlib import sha256
import hmac
import json
import os
from pathlib import Path
import re
import stat
import tempfile

SCHEMA="virtual60.v32.public-source-bank/1"
MAX_CASES=2048
MAX_EVENTS=64
MAX_BYTES=4*1024*1024
MAX_QUESTION_BYTES=1024
MAX_TEXT_BYTES=4096
KINDS=frozenset(("confirm","proposal","replace","revoke","conflict","noise"))
_CASE_KEYS={"case_id","question","scope","events"}
_SCOPE_KEYS={"project","entity","field"}
_EVENT_KEYS={"id","project","entity","field","kind","value","text"}
_ID=re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,95}",re.ASCII)
_HASH=re.compile(r"[0-9a-f]{64}",re.ASCII)
_REPARSE=getattr(stat,"FILE_ATTRIBUTE_REPARSE_POINT",0x400)


class MemoryError(ValueError):
    """Stable status for input rejection or failed integrity/scope verification."""
    def __init__(self,status,reason):
        self.status=status
        super().__init__(f"{status}: {reason}")


def _require(ok,why,status="invalid"):
    if not ok:
        raise MemoryError(status,why)


def _keys(obj,keys,which):
    _require(type(obj) is dict and set(obj)==keys,f"unexpected fields in public {which}")


def _id(value):
    _require(type(value) is str and _ID.fullmatch(value),"invalid opaque source or case id")
    return value


def _text(x,n,label,*,multiline=False):
    _require(type(x) is str and 0<len(x)<=n and bool(x.strip()),
             f"invalid {label} length")
    _require(all(c.isprintable() or (multiline and c in "\n\t") for c in x),
             f"nonprintable {label}")
    if not multiline:
        _require(x==x.strip(),f"leading or trailing space in {label}")
    try:
        _require(len(x.encode("utf-8"))<=n,f"{label} exceeds UTF-8 byte limit")
    except UnicodeError as exc:
        raise MemoryError("invalid",f"invalid Unicode in {label}") from exc
    return x


def _scope(scope):
    _keys(scope,_SCOPE_KEYS,"scope")
    return {key:_text(scope[key],128,key) for key in ("project","entity","field")}


def _event(event):
    _keys(event,_EVENT_KEYS,"event")
    kind=event["kind"]
    _require(type(kind) is str and kind in KINDS,"unknown public event kind")
    value=event["value"]
    return {"id":_id(event["id"]),
            **{name:_text(event[name],128,name) for name in ("project","entity","field")},
            "kind":kind,
            "value":None if value is None else _text(value,96,"value"),
            "text":_text(event["text"],MAX_TEXT_BYTES,"event text",multiline=True)}


def _case(case):
    _keys(case,_CASE_KEYS,"case")
    ev=case["events"]
    _require(type(ev) in (tuple,list) and len(ev)<=MAX_EVENTS,"invalid public event count")
    rows=[_event(row) for row in ev]
    _require(len({r["id"] for r in rows})==len(rows),"duplicate source id in one case")
    return {"case_id":_id(case["case_id"]),
            "question":_text(case["question"],MAX_QUESTION_BYTES,"question",multiline=True),
            "scope":_scope(case["scope"]),
            "events":rows}


def _cases(cases):
    _require(type(cases) in (list,tuple) and len(cases)<=MAX_CASES,"invalid public case count")
    normalized=[_case(case) for case in cases]
    _require(len({c["case_id"] for c in normalized})==len(normalized),"duplicate case id")
    return normalized


def _json(obj):
    return json.dumps(obj,ensure_ascii=False,allow_nan=False,sort_keys=True,
                      separators=(",",":")).encode("utf-8")


def _frame(cases):
    payload={"schema":SCHEMA,"cases":cases}
    dig=sha256(_json(payload)).hexdigest()
    raw=_json({"payload":payload,"sha256":dig})
    _require(len(raw)<=MAX_BYTES,"source bank exceeds physical byte limit")
    return raw,dig


def _digest(sha):
    _require(type(sha) is str and _HASH.fullmatch(sha),"expected SHA-256 identity","stale")
    return sha


def _regular(path):
    s=path.lstat()
    _require(stat.S_ISREG(s.st_mode) and not stat.S_ISLNK(s.st_mode)
             and not (getattr(s,"st_file_attributes",0)&_REPARSE),
             "source bank must be a regular, nonredirected file")


def _distinct(pairs):
    out={}
    for k,v in pairs:
        _require(k not in out,"duplicate JSON key")
        out[k]=v
    return out


def _nonfinite(_):
    raise MemoryError("invalid","numeric literal outside JSON grammar")


def save(path,public_cases):
    """Atomically write a canonical bank and return the validated payload SHA."""
    raw,sha=_frame(_cases(public_cases))
    path=Path(path)
    lock=path.with_name(path.name+".lock")
    try:
        fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    except OSError as exc:
        raise MemoryError("unavailable","public-bank writer busy or unavailable") from exc
    pending=None
    try:
        os.close(fd)
        if os.path.lexists(path):
            _regular(path)
        with tempfile.NamedTemporaryFile(dir=path.parent,prefix=path.name+".",
                                         suffix=".part",delete=False) as file:
            pending=file.name
            file.write(raw)
            file.flush()
            os.fsync(file.fileno())
        os.replace(pending,path)
        pending=None
        if os.name=="posix":
            dfd=os.open(path.parent,os.O_RDONLY)
            try:
                os.fsync(dfd)
            finally:
                os.close(dfd)
        return sha
    except OSError as exc:
        raise MemoryError("unavailable","could not commit public bank") from exc
    finally:
        if pending is not None:
            Path(pending).unlink(missing_ok=True)
        lock.unlink()


def load(path,expected_sha=None):
    """Fail closed on damaged, stale or noncanonical bytes before returning any case."""
    if expected_sha is not None:
        _digest(expected_sha)
    path=Path(path)
    try:
        _regular(path)
        with path.open("rb") as file:
            raw=file.read(MAX_BYTES+1)
    except OSError as exc:
        raise MemoryError("unavailable","cannot read public bank") from exc
    _require(0<len(raw)<=MAX_BYTES,"invalid physical source-bank size")
    try:
        obj=json.loads(raw.decode("utf-8"),object_pairs_hook=_distinct,parse_constant=_nonfinite)
        _keys(obj,{"payload","sha256"},"frame")
        payload,claimed=obj["payload"],obj["sha256"]
        _keys(payload,{"schema","cases"},"bank")
        _require(payload["schema"]==SCHEMA,"unsupported bank schema")
        _require(type(claimed) is str and _HASH.fullmatch(claimed)
                 and hmac.compare_digest(claimed,sha256(_json(payload)).hexdigest()),"bank checksum mismatch")
        if expected_sha is not None:
            _require(hmac.compare_digest(claimed,expected_sha),
                     "source bank differs from pinned payload","stale")
        cases=_cases(payload["cases"])
        checked,dig=_frame(cases)
        _require(checked==raw and dig==claimed,"noncanonical source bank")
        return tuple(cases)
    except (ValueError,TypeError,UnicodeError,RecursionError) as exc:
        if isinstance(exc,MemoryError):
            raise
        raise MemoryError("invalid","malformed public bank") from exc


def case_binding(case):
    """Query identity: exact case id, question text and requested scope, not an answer."""
    public=_case(case)
    return sha256(_json([SCHEMA,public["case_id"],public["question"],public["scope"]])).hexdigest()


def validated_case(bank,case_id,*,expected_scope=None,expected_binding=None):
    """Select exactly one detached public case, keeping its whole event order."""
    case_id=_id(case_id)
    _require(type(bank) in (tuple,list) and len(bank)<=MAX_CASES,"invalid loaded bank")
    matches=[c for c in bank if type(c) is dict and c.get("case_id")==case_id]
    _require(len(matches)==1,"case id absent or ambiguous","unknown_case")
    found=_case(matches[0])
    if expected_scope is not None:
        _require(found["scope"]==_scope(expected_scope),"query scope does not match pinned case","stale")
    if expected_binding is not None:
        _require(hmac.compare_digest(case_binding(found),_digest(expected_binding)),
                 "query identity does not match pinned case","stale")
    return found
