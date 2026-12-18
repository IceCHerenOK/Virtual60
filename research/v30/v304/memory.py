"""V30.4 append-only evidence and scoped, retractable forecasts.

The bounded synthetic catalogue is not an exhaustive world model. A strict
three-probe receipt certifies one observed instrument, never an unseen
category. Forecasts are replayed from their issuing prefix; refuting any
catalogue assumptions cannot rewrite genuine observations.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import tempfile

from ..v302.identify import PROBES, certify
from .laws import CATALOGUE, POINTS, infer, distribution, filter_candidates

SCHEMA="virtual60.v304.memory/1"
_LABEL=re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}",re.ASCII)
_HASH=re.compile(r"[0-9a-f]{64}",re.ASCII)
_MAX_EVENTS=128
_MAX_BYTES=131072


class MemoryError(ValueError):
    def __init__(self,status,reason=None):
        self.status=status
        super().__init__(status if reason is None else f"{status}: {reason}")


@dataclass(frozen=True,slots=True)
class Observation:
    id:str
    category:tuple
    instrument_id:str
    rows:tuple
    probe_ids:tuple
    permutation:tuple
    evidence_sha256:str
    counterexample_to:tuple=()
    law_counterexample:bool=False


@dataclass(frozen=True,slots=True)
class ForecastState:
    id:str|None
    category:tuple
    status:str
    law_status:str
    linear_distribution:tuple
    within_linear:tuple|None
    open_possible:bool
    exact_fact:tuple|None
    observed_permutations:tuple
    dependencies:tuple
    refuted_by:str|None=None
    superseded:bool=False


def _check(ok,reason,status="invalid_state"):
    if not ok:
        raise MemoryError(status,reason)


def _label(v,status="invalid_state"):
    _check(type(v) is str and _LABEL.fullmatch(v),"invalid scope or receipt label",status)
    return v


def _identity(family,revision,fingerprint,status="invalid_binding"):
    _label(family,status); _label(revision,status)
    _check(type(fingerprint) is str and _HASH.fullmatch(fingerprint),"invalid fingerprint",status)
    return family,revision,fingerprint


def _point(x,status="invalid_category"):
    _check(type(x) in (tuple,list) and 1<=len(x)<=4 and all(type(i) is int for i in x)
           and tuple(x) in POINTS,"outside registered category domain",status)
    return tuple(x)


def _raw_rows(rows,status="invalid_observation"):
    _check(type(rows) in (tuple,list) and len(rows)==3,"exactly three probe receipts required",status)
    out=[]
    for i,r in enumerate(rows):
        _check(type(r) in (tuple,list) and len(r)==2 and
               type(r[0]) in (tuple,list) and type(r[1]) in (tuple,list) and
               len(r[0])==len(r[1])==3 and
               all(type(n) is int and 0<=n<=16 for n in list(r[0])+list(r[1])) and
               tuple(r[0])==PROBES[i],"invalid canonical probe receipt",status)
        out.append((tuple(r[0]),tuple(r[1])))
    result=certify(out)
    _check(result.status=="identified","witnesses do not prove one permutation",status)
    return tuple(out),tuple(result.model["perm"])


def _keys(x,keys):
    _check(type(x) is dict and set(x)==set(keys),"wrong field set")


def _encode(obj):
    return json.dumps(obj,ensure_ascii=True,sort_keys=True,allow_nan=False,
                      separators=(",",":")).encode("ascii")


def _sha(obj):
    return hashlib.sha256(_encode(obj)).hexdigest()


def _distinct(pairs):
    out={}
    for k,v in pairs:
        _check(k not in out,"duplicate JSON key")
        out[k]=v
    return out


def _nonfinite(_):
    raise MemoryError("invalid_state","nonfinite numeric literal")


def _analysis(observations):
    return infer([(o.category,o.permutation) for o in observations])


def _forecast(category, observations, *, ident=None, candidates=None):
    if candidates is None:
        candidates=filter_candidates([(o.category,o.permutation) for o in observations])
    counts=tuple(sorted((tuple(k),v) for k,v in distribution(candidates,category).items() if v>0))
    observed=tuple(sorted({o.permutation for o in observations if o.category==category}))
    law="outside" if not candidates else "within_known_unique" if len(candidates)==1 else "feasible"
    if observed:
        status="observed" if len(observed)==1 else "heterogeneous"
        exact=observed[0] if len(observed)==1 else None
        deps=tuple(o.id for o in observations if o.category==category)
    else:
        status="provisional" if candidates else "outside"
        exact=None
        deps=tuple(o.id for o in observations)
    return ForecastState(ident,category,status,law,counts,
                         counts[0][0] if len(counts)==1 else None,True,exact,observed,deps)


def _refuter(issued,new,after):
    if issued.status!="provisional":
        return False
    if not after:
        return True
    return (new.category==issued.category and
            new.permutation not in {p for p,_ in issued.linear_distribution})


class LawMemory:
    """One explicit, pinned family/revision binding per file.

    Events and witness IDs are append-only under this API; the JSON snapshot
    is atomically replaced for crash safety. SHA-256 detects corruption, not
    malicious replay of an entire valid old artifact or falsified source data.
    """
    def __init__(self,path,family_id,revision,fingerprint):
        self.path=Path(path)
        self.binding=_identity(family_id,revision,fingerprint)
        self._seen=False
        self._read()

    def _replay(self,events,scope):
        _check(type(events) is list and len(events)<=_MAX_EVENTS,"oversized event list")
        observed=[]; issued={}
        used_probe_ids=set()
        candidates=CATALOGUE
        for i,event in enumerate(events,1):
            _check(type(event) is dict,"invalid event")
            kind=event.get("kind")
            if kind=="observation":
                _keys(event,("kind","id","category","instrument_id","rows","probe_ids","evidence_sha256"))
                ident=f"obs-{i}"
                _check(event["id"]==ident,"incorrect event identifier")
                category=_point(event["category"],"invalid_state")
                source=_label(event["instrument_id"])
                rows,p=_raw_rows(event["rows"],"invalid_state")
                ids=event["probe_ids"]
                _check(type(ids) in (tuple,list) and len(ids)==3,"invalid probe IDs")
                ids=tuple(_label(x) for x in ids)
                _check(len(set(ids))==3 and not used_probe_ids.intersection(ids),"duplicate probe ID")
                used_probe_ids.update(ids)
                expected=_sha([scope,ident,category,source,rows,ids])
                _check(event["evidence_sha256"]==expected,"bad witness digest")
                obs=Observation(ident,category,source,rows,ids,p,expected)
                before=candidates
                candidates=filter_candidates([(category,p)],before)
                refutes=[]
                for name,fc in list(issued.items()):
                    if _refuter(fc,obs,candidates):
                        issued[name]=replace(fc,status="refuted",refuted_by=obs.id)
                        refutes.append(name)
                observed.append(replace(obs,counterexample_to=tuple(refutes),
                                        law_counterexample=bool(before and not candidates)))
            elif kind=="forecast":
                _keys(event,("kind","id","category","prefix_sha256"))
                ident=f"forecast-{i}"
                _check(event["id"]==ident,"incorrect event identifier")
                cat=_point(event["category"],"invalid_state")
                expected=_sha([scope,ident,cat,[o.evidence_sha256 for o in observed]])
                _check(event["prefix_sha256"]==expected,"forecast dependencies were rewritten")
                issued[ident]=_forecast(cat,observed,ident=ident,candidates=candidates)
            else:
                raise MemoryError("invalid_state","unknown event type")
        return tuple(observed),issued

    def _read(self):
        try:
            with self.path.open("rb") as f:
                raw=f.read(_MAX_BYTES+1)
        except FileNotFoundError as e:
            if self._seen or not self.path.parent.is_dir():
                raise MemoryError("invalid_state","memory path disappeared") from e
            return [],(),{}
        except OSError as e:
            raise MemoryError("invalid_state","memory unreadable") from e
        _check(len(raw)<=_MAX_BYTES,"memory artifact too large")
        try:
            doc=json.loads(raw.decode("utf-8"), object_pairs_hook=_distinct,parse_constant=_nonfinite)
            _keys(doc,("payload","sha256"))
            p=doc["payload"]
            _keys(p,("schema","binding","events"))
            _check(p["schema"]==SCHEMA and type(p["binding"]) is list and len(p["binding"])==3,
                   "invalid scope schema")
            scope=_identity(*p["binding"],status="invalid_state")
            digest=doc["sha256"]
            _check(type(digest) is str and _HASH.fullmatch(digest) and
                   hmac.compare_digest(digest,_sha(p)),"payload digest mismatch")
            _check(scope==self.binding,"declared family/revision/fingerprint changed","stale")
            observed,issued=self._replay(p["events"],scope)
        except MemoryError:
            raise
        except (ValueError,TypeError,UnicodeError,RecursionError) as e:
            raise MemoryError("invalid_state","malformed memory") from e
        self._seen=True
        return p["events"],observed,issued

    def _write(self,make_event):
        lock=self.path.with_name(self.path.name+".lock")
        part=None
        try:
            fd=os.open(lock,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        except OSError as e:
            raise MemoryError("invalid_state","writer busy or unavailable") from e
        try:
            os.close(fd)
            events,observed,_=self._read()
            _check(len(events)<_MAX_EVENTS,"log full; refused rather than dropping evidence","capacity")
            event=make_event(len(events)+1,observed)
            events.append(event)
            new_observed,issued=self._replay(events,self.binding)
            p={"schema":SCHEMA,"binding":self.binding,"events":events}
            raw=_encode({"payload":p,"sha256":_sha(p)})
            _check(len(raw)<=_MAX_BYTES,"memory artifact too large","capacity")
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
            return new_observed[-1] if event["kind"]=="observation" else issued[event["id"]]
        except OSError as e:
            raise MemoryError("invalid_state","could not commit memory") from e
        finally:
            if part is not None:
                Path(part).unlink(missing_ok=True)
            lock.unlink()

    def observe(self,category,instrument_id,rows,*,probe_ids=None):
        """Append actual registered instrument measurements, not labels."""
        category=_point(category)
        instrument_id=_label(instrument_id,"invalid_observation")
        rows,_=_raw_rows(rows)
        if probe_ids is not None:
            _check(type(probe_ids) in (tuple,list) and len(probe_ids)==3,
                   "expected three probe IDs","invalid_observation")
            probe_ids=tuple(_label(i,"invalid_observation") for i in probe_ids)
        def event(i,_):
            ident=f"obs-{i}"
            ids=probe_ids if probe_ids is not None else tuple(f"{ident}:{j}" for j in (1,2,3))
            return dict(kind="observation",id=ident,category=category,
                        instrument_id=instrument_id,rows=rows,probe_ids=ids,
                        evidence_sha256=_sha([self.binding,ident,category,instrument_id,rows,ids]))
        return self._write(event)

    def observations(self):
        return self._read()[1]

    def analysis(self):
        return _analysis(self.observations())

    def forecast(self, category):
        """Recompute a read-only forecast, never a new evidence event."""
        return _forecast(_point(category),self.observations())

    def issue_forecast(self, category):
        category=_point(category)
        def event(i,observed):
            ident=f"forecast-{i}"
            return dict(kind="forecast",id=ident,category=category,prefix_sha256=
                        _sha([self.binding,ident,category,[o.evidence_sha256 for o in observed]]))
        return self._write(event)

    def issued_forecast(self, forecast_id):
        _,observed,issued=self._read()
        fc=issued.get(_label(forecast_id,"unknown"))
        _check(fc is not None,"unknown forecast receipt","unknown")
        if fc.status=="provisional":
            now=_forecast(fc.category,observed)
            if now.linear_distribution!=fc.linear_distribution:
                fc=replace(fc,superseded=True)
        return fc
