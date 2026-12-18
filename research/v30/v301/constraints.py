"""V30.1 public task constraints over synthetic triples only.

A task is world-independent. It carries no coefficients, names of worlds,
planner answers, code, or authority to invoke anything. For paths
s[0]...s[k], only s[1:k] is checked against forbidden: start and goal are
allowed at their respective endpoints, not if revisited strictly inside.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import re
from dataclasses import dataclass

SCHEMA = "virtual60.path-task.v1"
OPERATORS = ("op1", "op2", "op3")
MAX_STEPS = 5
N = 3
MODULUS = 17
_STATE_COUNT = MODULUS**N
_MAX_DOC_BYTES = 131_072
_FIELDS = frozenset({"schema", "start", "goal", "max_steps", "forbidden", "operators"})
Vec = tuple[int, int, int]


class TaskError(ValueError):
    """Malformed task or unverified against the supplied task fingerprint."""


@dataclass(frozen=True, slots=True)
class Task:
    start: Vec
    goal: Vec
    max_steps: int
    forbidden: frozenset[Vec]
    operators: tuple[str, str, str]
    sha256: str


def _triple(value: object) -> Vec:
    if (type(value) not in (list, tuple) or len(value) != N or
            not all(type(v) is int and 0 <= v < MODULUS for v in value)):
        raise TaskError("state must be exactly three integers in [0,16]")
    return tuple(value)


def _forbidden(values: object) -> frozenset[Vec]:
    if type(values) not in (list, tuple, set, frozenset) or len(values) > _STATE_COUNT:
        raise TaskError("forbidden must be a finite collection of distinct states")
    states = frozenset(_triple(value) for value in values)
    if len(states) != len(values):
        raise TaskError("duplicate forbidden state")
    return states


def _encode(start, goal, max_steps, forbidden) -> str:
    payload = {
        "schema": SCHEMA, "start": start, "goal": goal, "max_steps": max_steps,
        "forbidden": sorted(forbidden), "operators": OPERATORS,
    }
    return json.dumps(payload, sort_keys=True, ensure_ascii=True,
                      allow_nan=False, separators=(",", ":"))


def _bound(value) -> int:
    if type(value) is not int or not 0 <= value <= MAX_STEPS:
        raise TaskError("max_steps must be an integer in [0,5]")
    return value


def make_task(start: Vec, goal: Vec, max_steps: int, forbidden=()) -> str:
    """Author canonical synthetic task JSON, without choosing a hidden world."""
    return _encode(_triple(start), _triple(goal), _bound(max_steps), _forbidden(forbidden))


def _no_duplicates(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise TaskError("duplicate JSON key")
        out[key] = value
    return out


def _no_constants(_):
    raise TaskError("nonfinite numeric literal")


def parse_task(raw: str | bytes, *, expected_sha256: str | None = None) -> Task:
    """Validate schema and compute content SHA-256; optionally require an external pin.

    The hash covers task constraints only. It is not a signature, nor a pin
    of operator semantics. A/B worlds may intentionally share that hash.
    """
    if expected_sha256 is not None and (
            type(expected_sha256) is not str or
            re.fullmatch(r"[a-f0-9]{64}", expected_sha256) is None):
        raise TaskError("canonical SHA-256 pin required")
    try:
        if type(raw) not in (str, bytes) or len(raw) > _MAX_DOC_BYTES:
            raise TaskError("unsupported payload type or length")
        if type(raw) is bytes:
            raw = raw.decode("utf-8", "strict")
        if len(raw.encode("utf-8", "strict")) > _MAX_DOC_BYTES:
            raise TaskError("task exceeds parse size limit")
        obj = json.loads(raw, object_pairs_hook=_no_duplicates, parse_constant=_no_constants)
    except TaskError:
        raise
    except (ValueError, RecursionError, OverflowError) as exc:
        raise TaskError("malformed UTF-8/JSON task") from exc
    if type(obj) is not dict or set(obj) != _FIELDS or obj["schema"] != SCHEMA:
        raise TaskError("unsupported schema or fields")
    if obj["operators"] != list(OPERATORS):
        raise TaskError("operator identifiers must be exactly op1, op2, op3 in that order")
    start, goal = _triple(obj["start"]), _triple(obj["goal"])
    max_steps, forbidden = _bound(obj["max_steps"]), _forbidden(obj["forbidden"])
    encoded = _encode(start, goal, max_steps, forbidden)
    digest = hashlib.sha256(encoded.encode("ascii")).hexdigest()
    if expected_sha256 is not None and not hmac.compare_digest(digest, expected_sha256):
        raise TaskError("task digest mismatch")
    return Task(start, goal, max_steps, forbidden, OPERATORS, digest)
