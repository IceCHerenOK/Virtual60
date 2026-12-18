"""V30 bounded JSON experience store. Not an oracle; has no tool or model access.

Each physical file belongs to one arm. A raw entry keeps at most MAX_ROWS probe
pairs. A compiled entry keeps no raw pairs: only coefficients and a digest/count
of its evidence bound to source, revision and public-description fingerprint.
SHA-256 detects accidental damage; it does not authenticate a malicious editor.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
from pathlib import Path
import tempfile

SCHEMA = "virtual60.v30.experience/1"
MAX_BYTES, MAX_SOURCES, MAX_ROWS = 262144, 64, 32


class StateError(ValueError):
    """Invalid, stale, tombstoned, or busy state; never execute on this basis."""


def _require(ok, msg):
    if not ok:
        raise StateError(msg)


def _label(s):
    _require(type(s) is str and bool(s) and len(s) <= 256, "invalid binding label")
    try:
        n = len(s.encode("utf-8"))
    except UnicodeError as e:
        raise StateError("invalid binding encoding") from e
    _require(n <= 256 and all(ord(c) >= 32 for c in s), "invalid binding text")
    return s


def _keys(x, keys):
    _require(type(x) is dict and set(x) == set(keys), "unknown or missing schema fields")


def _json(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def _hash(x):
    return hashlib.sha256(_json(x)).hexdigest()


def _is_digest(x):
    return type(x) is str and len(x) == 64 and all(c in "0123456789abcdef" for c in x)


def _tuple(x, lo=0, hi=16):
    _require(type(x) in (list, tuple) and len(x) == 3 and
             all(type(n) is int and lo <= n <= hi for n in x), "invalid integer triple")
    return list(x)


def _model(m):
    _keys(m, ("perm","a","b"))
    p = _tuple(m["perm"],0,2)
    _require(len(set(p)) == 3, "not a permutation")
    return {"perm":p, "a":_tuple(m["a"],1,4), "b":_tuple(m["b"])}


def _row(pair):
    _require(type(pair) in (list,tuple) and len(pair) == 2, "invalid observation")
    return [_tuple(pair[0]), _tuple(pair[1])]


def _combine(old, new):
    # Ordered by first occurrence; remove oldest entries on overflow.
    _require(type(new) in (list,tuple) and len(new) <= MAX_ROWS, "batch too large")
    seen = {}
    out = []
    for pair in list(old) + list(new):
        x,y = _row(pair)
        k = tuple(x)
        if k in seen:
            _require(seen[k] == y, "conflicting observation")
            continue
        seen[k] = y
        out.append([x,y])
    return out


def _fresh(rev, fp):
    return {"revision":_label(rev), "fingerprint":_label(fp), "state":"active",
            "rows":[], "skill":None}


def _empty():
    return {"schema":SCHEMA, "entries":{}}


def _valid(payload):
    _keys(payload, ("schema","entries"))
    _require(payload["schema"] == SCHEMA, "unsupported storage schema")
    entries = payload["entries"]
    _require(type(entries) is dict and len(entries) <= MAX_SOURCES, "invalid source count")
    for source,e in entries.items():
        _label(source)
        _keys(e, ("revision","fingerprint","state","rows","skill"))
        _label(e["revision"]); _label(e["fingerprint"])
        _require(e["state"] in ("active","tombstone"), "unknown lifecycle state")
        rows,s = e["rows"],e["skill"]
        _require(type(rows) is list and _combine([],rows) == rows, "invalid raw evidence")
        if e["state"] == "tombstone":
            _require(not rows and s is None, "tombstone carries knowledge")
        if s is not None:
            _keys(s, ("family","coefficients","evidence_count","evidence_sha256"))
            _require(not rows and s["family"] == "affine-permutation-mod17-v1", "invalid skill type")
            _model(s["coefficients"])
            _require(type(s["evidence_count"]) is int and 1 <= s["evidence_count"] <= 2*MAX_ROWS
                     and _is_digest(s["evidence_sha256"]), "invalid provenance")
    return payload


def _distinct(pairs):
    out = {}
    for k,v in pairs:
        _require(k not in out, "duplicate JSON key")
        out[k] = v
    return out


class ExperienceStore:
    """Path is caller-owned; missing parents are not silently created.

    A short-lived exclusive write lock prevents lost updates across processes.
    If a writer crashes, reads still see only the old or the committed snapshot;
    writers fail closed until the operator removes the orphan lock.
    """
    def __init__(self, path):
        self.path = Path(path)
        self._seen = False
        self._load()

    def _load(self):
        try:
            with self.path.open("rb") as f:
                data = f.read(MAX_BYTES + 1)
        except FileNotFoundError:
            _require(not self._seen, "state disappeared")
            _require(self.path.parent.is_dir(), "missing state directory")
            return _empty()
        _require(len(data) <= MAX_BYTES, "state exceeds byte limit")
        try:
            doc = json.loads(data.decode("utf-8"), object_pairs_hook=_distinct)
            _keys(doc, ("sha256","payload"))
            p = _valid(doc["payload"])
            _require(_is_digest(doc["sha256"]) and hmac.compare_digest(_hash(p),doc["sha256"]),
                     "state checksum mismatch")
        except StateError:
            raise
        except (ValueError,TypeError,UnicodeError,RecursionError) as e:
            raise StateError("invalid state JSON") from e
        self._seen = True
        return p

    def _change(self, fn):
        lock = self.path.with_name(self.path.name + ".lock")
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError as e:
            raise StateError("state busy or interrupted writer") from e
        os.close(fd)
        tmp = None
        try:
            p = self._load()
            fn(p["entries"])
            _valid(p)
            data = _json({"payload":p, "sha256":_hash(p)})
            _require(len(data) <= MAX_BYTES, "state exceeds byte limit")
            with tempfile.NamedTemporaryFile(dir=self.path.parent,
                    prefix=self.path.name+".", suffix=".part", delete=False) as f:
                tmp = f.name
                f.write(data); f.flush(); os.fsync(f.fileno())
            os.replace(tmp,self.path)
            tmp = None
            self._seen = True
            if os.name == "posix":  # Windows os.replace is atomic; portable dir fsync unavailable there.
                dfd = os.open(self.path.parent, os.O_RDONLY)
                try:
                    os.fsync(dfd)
                finally:
                    os.close(dfd)
        finally:
            if tmp is not None:
                Path(tmp).unlink(missing_ok=True)
            lock.unlink()

    @staticmethod
    def _match(e, rev, fp):
        _label(rev); _label(fp)
        return e is not None and (e["revision"],e["fingerprint"]) == (rev,fp)

    def get_binding(self, source):
        e = self._load()["entries"].get(_label(source))
        return None if e is None else (e["revision"],e["fingerprint"])

    def is_tombstoned(self, source, revision, fingerprint):
        e = self._load()["entries"].get(_label(source))
        return self._match(e,revision,fingerprint) and e["state"] == "tombstone"

    def get_history(self, source, revision, fingerprint):
        e = self._load()["entries"].get(_label(source))
        if not self._match(e,revision,fingerprint) or e["state"] != "active":
            return []
        return [(tuple(x),tuple(y)) for x,y in e["rows"]]

    def get_skill(self, source, revision, fingerprint):
        e = self._load()["entries"].get(_label(source))
        if not self._match(e,revision,fingerprint) or e["state"] != "active" or e["skill"] is None:
            return None
        return e["skill"]["coefficients"]

    def get_provenance(self, source, revision, fingerprint):
        e = self._load()["entries"].get(_label(source))
        if not self._match(e,revision,fingerprint) or e["state"] != "active" or e["skill"] is None:
            return None
        return {"source":source,"revision":revision,"fingerprint":fingerprint,
                "evidence_count":e["skill"]["evidence_count"],
                "evidence_sha256":e["skill"]["evidence_sha256"]}

    def commit_verified(self, source, revision, fingerprint, observations, model=None):
        """One commit per independently verified acquisition. Does not verify against tool itself."""
        _label(source); _label(revision); _label(fingerprint)
        def update(entries):
            e = entries.setdefault(source,_fresh(revision,fingerprint))
            _require(self._match(e,revision,fingerprint), "stale binding: explicit rebind required")
            _require(e["state"] == "active","tombstone: explicit rebind required")
            _require(e["skill"] is None, "compiled entry immutable: explicit rebind required")
            combined = _combine(e["rows"],observations)
            if model is None:
                _require(bool(observations),"empty observation batch")
                e["rows"] = combined[-MAX_ROWS:]
                return
            m = _model(model)
            _require(bool(combined), "missing skill provenance")
            for x,y in combined:
                _require(y == [(m["a"][i] * x[m["perm"][i]] + m["b"][i]) % 17
                               for i in range(3)], "skill contradicts observation")
            e["skill"] = {"family":"affine-permutation-mod17-v1","coefficients":m,
                          "evidence_count":len(combined),
                          "evidence_sha256":_hash([source,revision,fingerprint,combined])}
            e["rows"] = []
        self._change(update)

    def append_observation(self, source, revision, fingerprint, x, y):
        self.commit_verified(source,revision,fingerprint,[(x,y)])

    def put_skill(self, source, revision, fingerprint, skill, evidence=()):
        self.commit_verified(source,revision,fingerprint,evidence,model=skill)

    def rollback(self, source, revision, fingerprint):
        """Revoke this binding (tombstone); cannot resurrect an earlier version."""
        _label(source); _label(revision); _label(fingerprint)
        def update(entries):
            _require(self._match(entries.get(source),revision,fingerprint), "cannot revoke unknown binding")
            entries[source] = dict(_fresh(revision,fingerprint),state="tombstone")
        self._change(update)

    def rebind(self, source, revision, fingerprint):
        """Explicit caller-authorized new epoch; forget all prior rows/coefficients."""
        _label(source); _label(revision); _label(fingerprint)
        self._change(lambda entries: entries.update({source:_fresh(revision,fingerprint)}))
