"""V30.2 epistemic evidence store for the bounded synthetic grammar only.

The store accepts only the predetermined probe inputs, never held-out goals
or episode transcripts. "Confirmed" is derived again on every read from an
exact three-probe certificate, not from a label or prior score. The checksum
is accidental corruption detection, not a signature of tool provenance.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import tempfile

from .identify import PROBES, certify, validate_model
from .runtime import NAME, _metadata

SCHEMA = "virtual60.v302.evidence/1"
_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", re.ASCII)
_DIGEST = re.compile(r"[0-9a-f]{64}", re.ASCII)
_MAX_BYTES = 16_384
_MAX_ENTRIES = 1
_STATES = ("hypothesis", "preferred", "confirmed_within_grammar", "refuted")


class EvidenceError(ValueError):
    def __init__(self,status,reason=None):
        self.status = status
        super().__init__(status if reason is None else f"{status}: {reason}")


@dataclass(frozen=True, slots=True)
class Snapshot:
    source: str
    revision: str
    fingerprint: str
    status: str
    observations: tuple
    preferred: dict | None
    model: dict | None
    evidence_sha256: str
    reason: str | None


def _check(ok, msg, status="invalid_state"):
    if not ok:
        raise EvidenceError(status,msg)


def _identity(source, revision, fingerprint, status="invalid_binding"):
    _check(type(source) is type(revision) is type(fingerprint) is str and
           source == NAME and _LABEL.fullmatch(revision) and
           _DIGEST.fullmatch(fingerprint), "malformed public tool binding", status)
    _check(hmac.compare_digest(_metadata(revision).fingerprint,fingerprint),
           "binding fingerprint is not the canonical J manifest", status)
    return source,revision,fingerprint


def _triple(vec):
    return type(vec) in (tuple,list) and len(vec)==3 and all(
        type(x) is int and 0<=x<17 for x in vec)


def _observations(rows, status="invalid_observations"):
    _check(type(rows) in (list,tuple) and len(rows)<=3, "expected up to three probe rows", status)
    out = []
    for i,row in enumerate(rows):
        _check(type(row) in (list,tuple) and len(row)==2 and
               _triple(row[0]) and _triple(row[1]) and tuple(row[0]) == PROBES[i],
               "observations must match the canonical probe prefix",status)
        out.append((tuple(row[0]),tuple(row[1])))
    return tuple(out)


def _model(value):
    if type(value) in (tuple,list) and len(value)==3:
        value = dict(zip(("perm","a","b"),value))
    _check(type(value) is dict and validate_model(value), "malformed model")
    return {f:tuple(value[f]) for f in ("perm","a","b")}


def _keys(x,keys):
    _check(type(x) is dict and set(x) == set(keys), "unknown or missing fields")


def _encode(x):
    return json.dumps(x,ensure_ascii=True,sort_keys=True,allow_nan=False,
                      separators=(",",":")).encode("ascii")


def _digest(obj):
    return hashlib.sha256(_encode(obj)).hexdigest()


def _distinct(pairs):
    out = {}
    for k,v in pairs:
        _check(k not in out,"duplicate JSON key")
        out[k]=v
    return out


def _discard_nonfinite(_):
    raise EvidenceError("invalid_state","nonfinite numeric literal")


def _entry(revision, fingerprint, rows=(), status="hypothesis", preferred=None, model=None, reason=None):
    return {"revision":revision,"fingerprint":fingerprint,"status":status,"rows":rows,
            "preferred":preferred,"model":model,"reason":reason}


def _decode_entry(source,e):
    _keys(e,("revision","fingerprint","status","rows","preferred","model","reason"))
    key = _identity(source,e["revision"],e["fingerprint"],"invalid_state")
    st = e["status"]
    _check(st in _STATES,"unknown epistemic state")
    rows = _observations(e["rows"],"invalid_state")
    result = certify(rows)
    preferred,model,reason = e["preferred"],e["model"],e["reason"]
    if st == "hypothesis":
        _check(len(rows)<=2 and result.status in ("insufficient","ambiguous") and
               preferred is None and model is None and reason is None,"invalid hypothesis")
    elif st == "preferred":
        _check(len(rows)==2 and result.status=="ambiguous" and model is None and reason is None,
               "preference can't be a confirmed model")
        preferred = _model(preferred)
        _check(any(preferred==_model(c) for c in result.candidates),
               "preference is not supported by the probes")
    elif st == "confirmed_within_grammar":
        _check(len(rows)==3 and result.status=="identified" and preferred is None and reason is None,
               "confirmation requires all three probes and a singleton")
        model = _model(model)
        _check(model == _model(result.model), "claimed model fails certification")
    else:
        _check(preferred is None and model is None and reason in ("revoked","contradiction"),
               "refuted state cannot supply a model")
        _check(result.status=="contradiction" if reason=="contradiction"
               else result.status in ("insufficient","ambiguous","identified"),
               "persisted evidence does not support refutation reason")
    return Snapshot(*key,st,rows,preferred,model,_digest([*key,rows]),reason)


class EvidenceStore:
    """Small persistent evidence map. Queries have no side effects."""
    def __init__(self,path):
        self.path=Path(path)
        self._seen=False
        self._read()

    def _read(self):
        try:
            with self.path.open("rb") as f:
                raw=f.read(_MAX_BYTES+1)
        except FileNotFoundError as e:
            if self._seen or not self.path.parent.is_dir():
                raise EvidenceError("invalid_state","state file or directory disappeared") from e
            return {}
        except OSError as e:
            raise EvidenceError("invalid_state","state is unreadable") from e
        _check(len(raw)<=_MAX_BYTES,"evidence file too large")
        try:
            wrapper=json.loads(raw.decode("utf-8"), object_pairs_hook=_distinct,
                               parse_constant=_discard_nonfinite)
            _keys(wrapper,("payload","sha256"))
            p=wrapper["payload"]
            _keys(p,("schema","entries"))
            _check(p["schema"]==SCHEMA and type(p["entries"]) is dict and
                   len(p["entries"])<=_MAX_ENTRIES,"invalid evidence schema")
            digest=wrapper["sha256"]
            _check(type(digest) is str and _DIGEST.fullmatch(digest) and
                   hmac.compare_digest(digest,_digest(p)),"checksum mismatch")
            for s,e in p["entries"].items():
                _decode_entry(s,e)
        except EvidenceError:
            raise
        except (ValueError,TypeError,UnicodeError,RecursionError) as e:
            raise EvidenceError("invalid_state","invalid evidence JSON") from e
        self._seen=True
        return p["entries"]

    def _write(self,update):
        lock = self.path.with_name(self.path.name+".lock")
        part = None
        try:
            fd = os.open(lock,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        except OSError as e:
            raise EvidenceError("invalid_state","evidence writer busy or unavailable") from e
        try:
            os.close(fd)
            entries = self._read()
            snapshot = update(entries)
            _check(len(entries)<=_MAX_ENTRIES,"too many bound operators")
            obj = {"schema":SCHEMA,"entries":entries}
            raw = _encode({"payload":obj,"sha256":_digest(obj)})
            _check(len(raw)<=_MAX_BYTES,"evidence file too large")
            with tempfile.NamedTemporaryFile(dir=self.path.parent,
                    prefix=self.path.name+".",suffix=".part",delete=False) as f:
                part = f.name
                f.write(raw); f.flush(); os.fsync(f.fileno())
            os.replace(part,self.path)
            self._seen=True
            part=None
            if os.name=="posix":
                dfd=os.open(self.path.parent,os.O_RDONLY)
                try:
                    os.fsync(dfd)
                finally:
                    os.close(dfd)
            return snapshot
        except OSError as e:
            raise EvidenceError("invalid_state","could not commit evidence") from e
        finally:
            if part is not None:
                Path(part).unlink(missing_ok=True)
            lock.unlink()

    @staticmethod
    def _get(entries,key):
        source,revision,fingerprint=key
        entry=entries.get(source)
        if entry is not None:
            _check((entry["revision"],entry["fingerprint"])==(revision,fingerprint),
                   "declared tool binding changed", "stale")
        return entry

    def load(self,source,revision,fingerprint):
        key=_identity(source,revision,fingerprint)
        entry=self._get(self._read(),key)
        _check(entry is not None,"no record for this operator","unknown")
        return _decode_entry(source,entry)

    def certified_model(self,source,revision,fingerprint):
        snap=self.load(source,revision,fingerprint)
        _check(snap.status=="confirmed_within_grammar","unsafe to use as a general model","unconfirmed")
        return snap.model

    def record(self,source,revision,fingerprint,observations,*,preference=None,confirm=False):
        key=_identity(source,revision,fingerprint)
        rows=_observations(observations)
        _check(type(confirm) is bool and not (confirm and preference is not None),
               "conflicting transition","invalid_transition")
        result=certify(rows)
        _check(result.status!="contradiction","probe outputs violate this grammar","contradiction")
        preferred=model=None
        if confirm:
            _check(len(rows)==3 and result.status=="identified",
                   "confirmation requires all three identifying probes","insufficient")
            status="confirmed_within_grammar"
            model=_model(result.model)
        elif preference is not None:
            _check(len(rows)==2 and result.status=="ambiguous",
                   "preference allowed only after exactly two ambiguous probes","invalid_transition")
            preferred=_model(preference)
            _check(any(preferred==_model(c) for c in result.candidates),
                   "preference has no supporting candidate","invalid_transition")
            status="preferred"
        else:
            _check(len(rows)<=2,"the third probe requires explicit certification","invalid_transition")
            status="hypothesis"
        entry=_entry(revision,fingerprint,rows,status,preferred,model)
        snapshot=_decode_entry(source,entry)

        def update(entries):
            old=self._get(entries,key)
            if old is not None:
                prev=_decode_entry(source,old)
                _check(prev.status!="refuted","refuted binding requires explicit rebind","refuted")
                _check(len(prev.observations)<=len(rows) and rows[:len(prev.observations)]==prev.observations,
                       "cannot rewrite the preceding probe evidence","invalid_transition")
                _check(prev.status!="preferred" or status!="hypothesis",
                       "cannot silently drop a persisted preference","invalid_transition")
            entries[source]=entry
            return snapshot
        return self._write(update)

    def refute(self,source,revision,fingerprint,observations=None):
        """Revoke one binding. If given fresh probes, require logical contradiction."""
        key=_identity(source,revision,fingerprint)
        def update(entries):
            old=self._get(entries,key)
            _check(old is not None,"no binding to revoke","unknown")
            prior=_decode_entry(source,old).observations
            rows=prior if observations is None else _observations(observations)
            reason="revoked" if observations is None else "contradiction"
            _check(rows[:len(prior)]==prior and
                   (reason=="revoked" or certify(rows).status=="contradiction"),
                   "refutation must extend the existing evidence and prove contradiction",
                   "invalid_transition")
            if old["status"]=="refuted":
                return _decode_entry(source,old)
            entry=_entry(revision,fingerprint,rows,"refuted",reason=reason)
            snap=_decode_entry(source,entry)
            entries[source]=entry
            return snap
        return self._write(update)

    def rebind(self,source,revision,fingerprint):
        """Explicitly clear an operator's history before a fresh acquisition."""
        _identity(source,revision,fingerprint)
        def update(entries):
            e=_entry(revision,fingerprint)
            entries[source]=e
            return _decode_entry(source,e)
        return self._write(update)
