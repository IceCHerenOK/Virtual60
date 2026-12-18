"""A small typed, event-sourced memory resolver. No language-model inference."""

from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
from hmac import compare_digest
import json
import re
from typing import TypeAlias

Scalar: TypeAlias = str | int | bool
SCHEMA = "typed-memory-ledger/1"
MAX_EVENTS = 512
MAX_BYTES = 2 * 1024 * 1024
MAX_TEXT_BYTES = 512
_MAX_INTEGER = (1 << 53) - 1
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", re.ASCII)
_SHA256 = re.compile(r"[a-f0-9]{64}", re.ASCII)
_VALUE_KINDS = frozenset({"set", "propose"})
_REF_KINDS = frozenset({"confirm", "retract"})
_KINDS = _VALUE_KINDS | _REF_KINDS | {"clear"}


class LedgerError(ValueError):
    """Fail-closed input or state error with a stable human-readable code."""

    def __init__(self, code: str, reason: str) -> None:
        self.code = code
        super().__init__(f"{code}: {reason}")


def _require(ok: bool, code: str, reason: str) -> None:
    if not ok:
        raise LedgerError(code, reason)


def _identifier(value: object, label: str) -> None:
    _require(type(value) is str and _ID.fullmatch(value) is not None,
             "invalid_id", f"invalid {label}")


def _scalar(value: object) -> None:
    valid = type(value) is bool
    if type(value) is int:
        valid = -_MAX_INTEGER <= value <= _MAX_INTEGER
    if type(value) is str:
        try:
            valid = len(value.encode("utf-8")) <= MAX_TEXT_BYTES
        except UnicodeError:
            valid = False
    _require(valid, "invalid_value", "expected a bounded string, integer, or boolean")


@dataclass(frozen=True, slots=True)
class Scope:
    project: str
    entity: str
    field: str

    def __post_init__(self) -> None:
        _identifier(self.project, "project")
        _identifier(self.entity, "entity")
        _identifier(self.field, "field")

    def as_dict(self) -> dict[str, str]:
        return {"project": self.project, "entity": self.entity, "field": self.field}

    @classmethod
    def from_dict(cls, data: object) -> Scope:
        _require(type(data) is dict and data.keys() == {"project", "entity", "field"},
                 "invalid_scope", "expected exactly project, entity, and field")
        return cls(data["project"], data["entity"], data["field"])


@dataclass(frozen=True, slots=True)
class Event:
    event_id: str
    scope: Scope
    kind: str
    value: Scalar | None = None
    target: str | None = None

    def __post_init__(self) -> None:
        _identifier(self.event_id, "event ID")
        _require(type(self.scope) is Scope, "invalid_scope", "expected a Scope")
        _require(type(self.kind) is str and self.kind in _KINDS,
                 "invalid_kind", "unsupported event kind")
        if self.kind in _VALUE_KINDS:
            _require(self.target is None, "invalid_event", "value events cannot name a target")
            _scalar(self.value)
        elif self.kind in _REF_KINDS:
            _require(self.value is None, "invalid_event", "reference events cannot supply a value")
            _identifier(self.target, "target event ID")
        else:
            _require(self.target is None and self.value is None,
                     "invalid_event", "clear has neither a target nor a value")

    def as_dict(self) -> dict[str, object]:
        row: dict[str, object] = {
            "id": self.event_id, "scope": self.scope.as_dict(), "kind": self.kind,
        }
        if self.kind in _VALUE_KINDS:
            row["value"] = self.value
        if self.kind in _REF_KINDS:
            row["target"] = self.target
        return row

    @classmethod
    def from_dict(cls, row: object) -> Event:
        _require(type(row) is dict, "invalid_event", "expected an event object")
        base = {"id", "scope", "kind"}
        kind = row.get("kind")
        _require(type(kind) is str and kind in _KINDS,
                 "invalid_kind", "unsupported event kind")
        extra = ({"value"} if kind in _VALUE_KINDS else
                 {"target"} if kind in _REF_KINDS else set())
        _require(row.keys() == base | extra,
                 "invalid_event", "missing or unexpected event fields")
        return cls(row["id"], Scope.from_dict(row["scope"]), kind,
                   row.get("value"), row.get("target"))


@dataclass(frozen=True, slots=True)
class Resolution:
    status: str
    value: Scalar | None
    evidence_ids: tuple[str, ...]
    reason: str
    pending_id: str | None = None

    def as_dict(self) -> dict[str, object]:
        return {
            "status": self.status, "value": self.value,
            "evidence_ids": list(self.evidence_ids), "reason": self.reason,
            "pending_id": self.pending_id,
        }


_UNKNOWN = Resolution("unknown", None, (), "not_observed")


def _bytes(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=True, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("ascii")


def _digest(raw: bytes) -> str:
    return sha256(raw).hexdigest()


def _pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        _require(key not in result, "invalid_json", "duplicate object field")
        result[key] = value
    return result


def _constant(_: str) -> None:
    raise LedgerError("invalid_json", "nonfinite JSON value")


def _parse(raw: bytes) -> object:
    _require(type(raw) is bytes and 0 < len(raw) <= MAX_BYTES,
             "invalid_size", "expected bounded UTF-8 bytes")
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs,
                          parse_constant=_constant)
    except (ValueError, RecursionError) as exc:
        if isinstance(exc, LedgerError):
            raise
        raise LedgerError("invalid_json", "malformed UTF-8 JSON") from exc


class Ledger:
    """Append typed events; resolve only facts in the exact requested scope."""

    def __init__(self) -> None:
        self._events: list[Event] = []
        self._index: dict[str, Event] = {}
        self._states: dict[Scope, Resolution] = {}

    @property
    def events(self) -> tuple[Event, ...]:
        """Immutable event-history snapshot in arrival order."""
        return tuple(self._events)

    def resolve(self, scope: Scope) -> Resolution:
        _require(type(scope) is Scope, "invalid_scope", "expected a Scope")
        return self._states.get(scope, _UNKNOWN)

    def append(self, event: Event) -> Resolution:
        """Validate one event before committing it; rejection does not mutate history."""
        _require(type(event) is Event, "invalid_event", "expected a typed Event")
        _require(len(self._events) < MAX_EVENTS, "limit", "event limit reached")
        _require(event.event_id not in self._index, "duplicate_id", "event ID already present")
        prior = self.resolve(event.scope)
        key = event.event_id
        if event.kind == "set":
            new = Resolution("known", event.value, (key,), "assigned")
        elif event.kind == "propose":
            new = replace(prior, pending_id=key)
        elif event.kind == "clear":
            new = Resolution("unknown", None, (key,), "cleared")
        else:
            target = self._index.get(event.target)
            _require(target is not None and target.scope == event.scope,
                     "invalid_target", "target is not a prior event in this exact scope")
            if event.kind == "confirm":
                _require(target.kind == "propose" and target.event_id == prior.pending_id,
                         "stale_target", "only the current pending proposal can be confirmed")
                new = Resolution("known", target.value, (target.event_id, key), "confirmed")
            elif target.event_id == prior.pending_id:
                # Reject only the pending proposal; the confirmed answer is unchanged.
                new = replace(prior, pending_id=None)
            else:
                _require(prior.status == "known" and prior.evidence_ids[-1] == target.event_id,
                         "stale_target", "only the current assertion can be retracted")
                # Retraction cannot make an earlier, superseded value current again.
                new = Resolution("unknown", None, (*prior.evidence_ids, key), "retracted")

        self._events.append(event)
        self._index[key] = event
        self._states[event.scope] = new
        return new

    @classmethod
    def from_rows(cls, rows: object) -> Ledger:
        _require(type(rows) is list and len(rows) <= MAX_EVENTS,
                 "invalid_events", "expected a bounded list of events")
        ledger = cls()
        for row in rows:
            ledger.append(Event.from_dict(row))
        return ledger

    @classmethod
    def from_events_json(cls, raw: bytes) -> Ledger:
        """Replay a plain JSON array supplied by a trusted producer."""
        return cls.from_rows(_parse(raw))

    def to_bytes(self) -> bytes:
        """Encode a canonical, checksummed snapshot without filesystem I/O."""
        payload = {"schema": SCHEMA, "events": [e.as_dict() for e in self._events]}
        raw = _bytes({"payload": payload, "sha256": _digest(_bytes(payload))})
        _require(len(raw) <= MAX_BYTES, "invalid_size", "snapshot exceeds byte limit")
        return raw

    @classmethod
    def from_bytes(cls, raw: bytes) -> Ledger:
        """Validate the snapshot then replay every transition; SHA is not authentication."""
        frame = _parse(raw)
        _require(type(frame) is dict and frame.keys() == {"payload", "sha256"},
                 "invalid_snapshot", "invalid snapshot envelope")
        payload, digest = frame["payload"], frame["sha256"]
        _require(type(payload) is dict and payload.keys() == {"schema", "events"}
                 and payload["schema"] == SCHEMA,
                 "invalid_snapshot", "unsupported payload schema")
        _require(type(digest) is str and _SHA256.fullmatch(digest) is not None,
                 "invalid_snapshot", "malformed snapshot checksum")
        try:
            actual = _digest(_bytes(payload))
        except (ValueError, RecursionError) as exc:
            raise LedgerError("invalid_snapshot", "invalid snapshot payload") from exc
        _require(compare_digest(actual, digest), "checksum", "snapshot checksum mismatch")
        restored = cls.from_rows(payload["events"])
        _require(restored.to_bytes() == raw, "noncanonical", "snapshot not in canonical byte format")
        return restored
