"""Public contract for a synthetic instrument, independent of the hidden map.

The only values are declarative, not executable. A canonical SHA from trusted
configuration pins the contract's *text*, not its truth in any simulator.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import re
from dataclasses import dataclass

SCHEMA = "virtual60.transfer-contract.v1"
SHARED_PERMUTATION = "shared_permutation"
OPEN = "open"
MAX_BYTES = 2048
_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", re.ASCII)
_SHA_RE = re.compile(r"[a-f0-9]{64}", re.ASCII)
_FIELDS = frozenset({"schema", "name", "revision", "family_id", "relation"})


class ContractError(ValueError):
    """Malformed/unpinned contract. No assumption should be installed."""


@dataclass(frozen=True, slots=True)
class Contract:
    name: str
    revision: str
    family_id: str
    relation: str
    sha256: str

    @property
    def schema(self) -> str:
        return SCHEMA


def _identifier(value: object) -> str:
    if type(value) is not str or _ID_RE.fullmatch(value) is None:
        raise ContractError("invalid name, revision, or family identifier")
    return value


def _pin(value: object) -> str:
    if type(value) is not str or _SHA_RE.fullmatch(value) is None:
        raise ContractError("canonical SHA-256 pin required")
    return value


def make_contract(name: str, revision: str, family_id: str, relation: str) -> str:
    """Author canonical fixture JSON with no oracle parameters or target labels."""
    if type(relation) is not str or relation not in (SHARED_PERMUTATION, OPEN):
        raise ContractError("unknown relation")
    obj = {"schema": SCHEMA, "name": _identifier(name), "revision": _identifier(revision),
           "family_id": _identifier(family_id), "relation": relation}
    return json.dumps(obj, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def _object(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ContractError("duplicate key")
        out[key] = value
    return out


def _reject_constant(_):
    raise ContractError("nonfinite numeric literal")


def _load(raw: str | bytes) -> dict:
    try:
        if type(raw) not in (str, bytes) or len(raw) > MAX_BYTES:
            raise ContractError("unsupported payload type or length")
        if type(raw) is bytes:
            raw = raw.decode("utf-8", "strict")
        if len(raw.encode("utf-8", "strict")) > MAX_BYTES:
            raise ContractError("contract exceeds parse limit")
        obj = json.loads(raw, object_pairs_hook=_object, parse_constant=_reject_constant)
        if type(obj) is not dict or set(obj) != _FIELDS or obj["schema"] != SCHEMA:
            raise ContractError("unsupported schema or fields")
        return obj
    except ContractError:
        raise
    except (ValueError, RecursionError, OverflowError) as exc:
        raise ContractError("malformed UTF-8/JSON contract") from exc


def _digest(canonical: str) -> str:
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


def contract_sha256(raw: str | bytes) -> str:
    """Compute canonical digest for trusted fixture authoring, not authorization."""
    obj = _load(raw)
    return _digest(make_contract(obj["name"], obj["revision"], obj["family_id"], obj["relation"]))


def parse_contract(raw: str | bytes, *, expected_name: str, expected_revision: str,
                   expected_sha256: str) -> Contract:
    """Validate against separately pinned current tool identity and contract digest."""
    expected_name, expected_revision = _identifier(expected_name), _identifier(expected_revision)
    expected_sha256 = _pin(expected_sha256)
    obj = _load(raw)
    canonical = make_contract(obj["name"], obj["revision"], obj["family_id"], obj["relation"])
    digest = _digest(canonical)
    if (obj["name"], obj["revision"]) != (expected_name, expected_revision):
        raise ContractError("instrument name or revision mismatch")
    if not hmac.compare_digest(digest, expected_sha256):
        raise ContractError("contract digest mismatch")
    return Contract(obj["name"], obj["revision"], obj["family_id"], obj["relation"], digest)


def validate_contract(contract: Contract, *, expected_name: str, expected_revision: str,
                      expected_sha256: str) -> Contract:
    """Check a typed handoff too: a dataclass can be constructed without parsing."""
    if type(contract) is not Contract:
        raise ContractError("typed Contract required")
    raw = make_contract(contract.name, contract.revision, contract.family_id, contract.relation)
    parsed = parse_contract(raw, expected_name=expected_name, expected_revision=expected_revision,
                            expected_sha256=expected_sha256)
    if not hmac.compare_digest(_pin(contract.sha256), parsed.sha256):
        raise ContractError("typed contract digest mismatch")
    return parsed
