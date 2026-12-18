"""V30.3 exact family-permutation store, using only acquired anchor witnesses.

The caller supplies independently verified *anchor* contract fingerprint. A
target has its own public contract and may only use this record conditionally
on its declared relation plus a matching family and revision. This store does
not authenticate a server or turn a conditional answer into strict knowledge.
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

from ..v302.identify import PROBES, certify, predict

SCHEMA = "virtual60.v303.family-law/1"
_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", re.ASCII)
_HASH = re.compile(r"[0-9a-f]{64}",re.ASCII)
_MODES = ("history","skill","forget_p")
_STATES = ("incomplete","confirmed","forgotten","revoked")
_MAX_BYTES = 8192


class LawError(ValueError):
    def __init__(self,status,reason=None):
        self.status=status
        super().__init__(status if reason is None else f"{status}: {reason}")


@dataclass(frozen=True, slots=True)
class Anchor:
    status: str
    family_id: str
    revision: str
    fingerprint: str
    permutation: tuple | None
    observations: tuple
    mode: str
    proof_sha256: str | None


def _check(ok,reason,status="invalid_state"):
    if not ok:
        raise LawError(status,reason)


def _identity(family_id,revision,fingerprint,status="invalid_binding"):
    _check(type(family_id) is type(revision) is type(fingerprint) is str and
           _LABEL.fullmatch(family_id) and _LABEL.fullmatch(revision) and
           _HASH.fullmatch(fingerprint),"malformed family/revision/anchor pin",status)
    return family_id,revision,fingerprint


def _vec(x):
    return type(x) in (tuple,list) and len(x)==3 and all(type(i) is int and 0<=i<=16 for i in x)


def _rows(xs, error="invalid_observations"):
    _check(type(xs) in (tuple,list) and len(xs)<=3,"expected at most three anchor probes",error)
    out=[]
    for i,r in enumerate(xs):
        _check(type(r) in (tuple,list) and len(r)==2 and _vec(r[0]) and _vec(r[1]) and
               tuple(r[0])==PROBES[i],"noncanonical anchor witness prefix",error)
        out.append((tuple(r[0]),tuple(r[1])))
    return tuple(out)


def _compatible_prefix(rows):
    if len(rows)>=2:
        # Distinguishes nonzero slopes from contradictory nominal witnesses.
        b=rows[0][1]
        a=tuple((v-w)%17 for v,w in zip(rows[1][1],b))
        return all(a)
    return True


def _proof_permutation(rows,perm,third):
    """Check a structured skill without enumerating the six permutations.

    D2's third witness contains three different residues. Because the first
    two witnesses establish nonzero slopes, each observed third-coordinate
    result matches exactly one source index. A candidate fitting all witnesses
    is therefore unique in V302's family, provided it is a bijection.
    """
    _check(len(rows)==2 and _compatible_prefix(rows) and _vec(perm) and
           set(perm)=={0,1,2} and _vec(third),"malformed skill proof")
    b=rows[0][1]
    a=tuple((v-w)%17 for v,w in zip(rows[1][1],b))
    _check(predict({"perm":tuple(perm),"a":a,"b":b},PROBES[2])==tuple(third),
           "law disagrees with third anchor witness")
    return tuple(perm)


def _keys(x,keys):
    _check(type(x) is dict and set(x)==set(keys),"unknown or missing law fields")


def _encode(obj):
    return json.dumps(obj,sort_keys=True,ensure_ascii=True,allow_nan=False,
                      separators=(",",":")).encode("ascii")


def _sha(obj):
    return hashlib.sha256(_encode(obj)).hexdigest()


def _decode(record,mode):
    _keys(record,("mode","status","family_id","revision","fingerprint","rows","p","third"))
    key=_identity(record["family_id"],record["revision"],record["fingerprint"],"invalid_state")
    status=record["status"]
    _check(record["mode"]==mode and status in _STATES,"mode or state mismatch")
    rows=_rows(record["rows"],"invalid_state")
    _check(_compatible_prefix(rows),"contradictory anchor prefix")
    p,third=record["p"],record["third"]
    if status=="confirmed" and mode=="history":
        _check(len(rows)==3 and p is None and third is None,
               "raw history must contain exactly three witnesses and no computed permutation")
        result=certify(rows)
        _check(result.status=="identified","raw history does not prove a permutation")
        return Anchor(status,*key,tuple(result.model["perm"]),rows,mode,_sha(record))
    if status=="confirmed" and mode=="skill":
        p=_proof_permutation(rows,p,third)
        return Anchor(status,*key,p,rows,mode,_sha(record))
    _check(status!="confirmed" and len(rows)<=2 and p is None and third is None,
           "unconfirmed record exposes permutation-dependent data")
    _check(mode!="forget_p" or status!="incomplete","ablation requires forgotten state")
    return Anchor(status,*key,None,rows,mode,None)


def _distinct(pairs):
    out={}
    for k,v in pairs:
        _check(k not in out,"duplicate JSON key")
        out[k]=v
    return out


def _nonfinite(_):
    raise LawError("invalid_state","nonfinite numeric literal")


class LawStore:
    """One anchor binding per artifact; separate files for experimental arms."""

    def __init__(self,path,mode):
        _check(mode in _MODES,"unknown storage mode","invalid_mode")
        self.path=Path(path)
        self.mode=mode
        self._seen=False
        self._read()

    def _read(self):
        try:
            with self.path.open("rb") as f:
                raw=f.read(_MAX_BYTES+1)
        except FileNotFoundError as e:
            if self._seen or not self.path.parent.is_dir():
                raise LawError("invalid_state","state path disappeared") from e
            return None
        except OSError as e:
            raise LawError("invalid_state","state is unreadable") from e
        _check(len(raw)<=_MAX_BYTES,"law artifact is too large")
        try:
            wrapper=json.loads(raw.decode("utf-8"), object_pairs_hook=_distinct,parse_constant=_nonfinite)
            _keys(wrapper,("payload","sha256"))
            p=wrapper["payload"]
            _keys(p,("schema","record"))
            d=wrapper["sha256"]
            _check(p["schema"]==SCHEMA and type(d) is str and _HASH.fullmatch(d) and
                   hmac.compare_digest(d,_sha(p)),"schema or checksum mismatch")
            snap=_decode(p["record"],self.mode)
        except LawError:
            raise
        except (ValueError,TypeError,UnicodeError,RecursionError) as e:
            raise LawError("invalid_state","malformed law artifact") from e
        self._seen=True
        return snap

    def _write(self,update):
        lock=self.path.with_name(self.path.name+".lock")
        part=None
        try:
            fd=os.open(lock,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        except OSError as e:
            raise LawError("invalid_state","writer busy or unavailable") from e
        try:
            os.close(fd)
            rec=update(self._read())
            snap=_decode(rec,self.mode)
            p={"schema":SCHEMA,"record":rec}
            raw=_encode({"payload":p,"sha256":_sha(p)})
            _check(len(raw)<=_MAX_BYTES,"law artifact is too large")
            with tempfile.NamedTemporaryFile(dir=self.path.parent,
                    prefix=self.path.name+".",suffix=".part",delete=False) as f:
                part=f.name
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
            return snap
        except OSError as e:
            raise LawError("invalid_state","could not commit law artifact") from e
        finally:
            if part is not None:
                Path(part).unlink(missing_ok=True)
            lock.unlink()

    def _record(self,key,rows,status,p=None,third=None):
        f,r,h=key
        return {"mode":self.mode,"status":status,"family_id":f,"revision":r,
                "fingerprint":h,"rows":rows,"p":p,"third":third}

    @staticmethod
    def _binding(prev,key):
        if prev is not None:
            _check((prev.family_id,prev.revision,prev.fingerprint)==key,
                   "family/revision/anchor binding does not match","stale")

    def record_anchor(self,family_id,revision,fingerprint,observations):
        key=_identity(family_id,revision,fingerprint)
        if self.mode=="forget_p":
            # Never inspect, hash, validate, or retain any third response.
            _check(type(observations) in (list,tuple) and len(observations) in (2,3),
                   "ablation requires exactly the first two probes","invalid_observations")
            rows=_rows(observations[:2])
            _check(_compatible_prefix(rows),"anchor evidence contradicts grammar","contradiction")
            rec=self._record(key,rows,"forgotten")
        else:
            rows=_rows(observations)
            _check(_compatible_prefix(rows),"anchor evidence contradicts grammar","contradiction")
            if len(rows)<3:
                rec=self._record(key,rows,"incomplete")
            else:
                result=certify(rows)
                _check(result.status=="identified","third witness did not prove exact P","contradiction")
                rec=(self._record(key,rows,"confirmed") if self.mode=="history" else
                     self._record(key,rows[:2],"confirmed",tuple(result.model["perm"]),rows[2][1]))
        def update(prev):
            self._binding(prev,key)
            if prev is not None:
                _check(prev.status in ("incomplete","forgotten") and
                       prev.observations==rows[:len(prev.observations)] and
                       (prev.status!="forgotten" or self.mode=="forget_p"),
                       "cannot overwrite an established, forgotten, or revoked anchor","invalid_transition")
            return rec
        return self._write(update)

    def load(self,family_id,revision,fingerprint):
        key=_identity(family_id,revision,fingerprint)
        prev=self._read()
        _check(prev is not None,"no anchor evidence","unknown")
        self._binding(prev,key)
        return prev

    def load_permutation(self,family_id,revision,fingerprint):
        s=self.load(family_id,revision,fingerprint)
        _check(s.status=="confirmed","anchor has no usable P",s.status)
        return s.permutation

    def is_current(self,anchor):
        """Check dependencies before reusing a formerly confirmed anchor."""
        if type(anchor) is not Anchor or anchor.status!="confirmed" or anchor.proof_sha256 is None:
            return False
        try:
            state=self.load(anchor.family_id,anchor.revision,anchor.fingerprint)
        except LawError:
            return False
        return (state.status=="confirmed" and state.proof_sha256==anchor.proof_sha256
                and state.permutation==anchor.permutation and state.mode==anchor.mode)

    def revoke(self,family_id,revision,fingerprint,*,expected_proof=None):
        """Evaluator records a scope-wide audit invalidation, not another probe."""
        key=_identity(family_id,revision,fingerprint)
        def update(prev):
            _check(prev is not None,"no anchor evidence","unknown")
            self._binding(prev,key)
            if expected_proof is not None:
                _check(prev.proof_sha256==expected_proof,
                       "audit no longer matches the stored proof","stale")
            return self._record(key,prev.observations[:2],"revoked")
        return self._write(update)

    def forget_p(self,family_id,revision,fingerprint):
        """Ablate this file irreversibly while keeping the first two witnesses."""
        key=_identity(family_id,revision,fingerprint)
        def update(prev):
            _check(prev is not None,"no anchor evidence","unknown")
            self._binding(prev,key)
            _check(prev.status!="revoked" and len(prev.observations)>=2,
                   "ablation needs two nonrevoked observations","invalid_transition")
            return self._record(key,prev.observations[:2],"forgotten")
        return self._write(update)
