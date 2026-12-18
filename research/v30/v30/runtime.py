"""V30 bounded, serialized, in-process arithmetic tool.

Trust boundary: evaluator constructs fixture + immutable public metadata; planner only
receives TupleSession. This is a cooperative Python interface, not a sandbox against
hostile Python reflection. Never load a third-party callable, an external editor, or a
.v60 file. The legacy DSLs (see LANG21/22/23.md) are version-specific and distinct:
V30 can record an inert content reference but does not parse, compile or run those DSLs.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import re
from threading import Lock
from time import perf_counter_ns

Vec = tuple[int, int, int]
MOD = 17
SCHEMA_ID = "v30.tuple3.mod17.affine-permutation/1"
_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", re.ASCII)
MAX_BUDGET = 1024
MAX_MANIFEST_BYTES = 16_384


class BudgetExceeded(RuntimeError):
    """No remaining calls; the oracle was not contacted."""


class ToolInputError(RuntimeError):
    """Malformed tuple; one attempt charged but the oracle was not contacted."""


class ToolExecutionError(RuntimeError):
    """The allowed fixture failed or returned a malformed answer; charged."""


def _vec(value):
    if type(value) not in (tuple, list) or len(value) != 3:
        raise ValueError("expected three residues")
    if any(type(x) is not int or not 0 <= x < MOD for x in value):
        raise ValueError("expected integers in [0,16]")
    return tuple(value)


def _label(value, field):
    if type(value) is not str or not _LABEL.fullmatch(value):
        raise ValueError("invalid " + field)
    return value


class _AffineFixture:
    __slots__ = ("__permutation", "__scales", "__offsets")

    def __init__(self, permutation, scales, offsets):
        p, a, b = map(_vec, (permutation, scales, offsets))
        if tuple(sorted(p)) != (0, 1, 2):
            raise ValueError("invalid permutation")
        if not all(x in (1, 2, 3, 4) for x in a):
            raise ValueError("invalid scales")
        self.__permutation, self.__scales, self.__offsets = p, a, b

    def __call__(self, x):
        return tuple((a * x[i] + b) % MOD for i, a, b in
                     zip(self.__permutation, self.__scales, self.__offsets))


def make_affine_oracle(permutation, scales, offsets):
    """Privileged evaluator-side fixture. Do not pass this to a planner directly."""
    return _AffineFixture(permutation, scales, offsets)


@dataclass(frozen=True, slots=True)
class ToolMetadata:
    name: str
    revision: str
    description: str
    fingerprint: str


@dataclass(frozen=True, slots=True)
class CallRecord:
    index: int
    x: Vec | None
    y: Vec | None
    status: str
    elapsed_ns: int


@dataclass(frozen=True, slots=True)
class InertV60Ref:
    """Digest and byte length only. No path, handle, program or dispatch."""
    sha256: str
    size_bytes: int


def inert_v60_ref(raw: bytes) -> InertV60Ref:
    """Identity of opaque bytes, not a certificate of DSL format or compatibility."""
    if type(raw) is not bytes or len(raw) > 65536:
        raise ValueError("expected up to 65536 bytes of opaque source")
    return InertV60Ref(sha256(raw).hexdigest(), len(raw))


class TupleSession:
    """Exactly one synthetic tool and one global quota; new sessions are evaluator-owned."""
    __slots__ = ("__meta", "__oracle", "__limit", "__records", "__lock")

    def __init__(self, oracle, *, description, revision, budget, name="tuplebox"):
        if type(oracle) is not _AffineFixture:
            raise TypeError("only the built-in synthetic tuple fixture is allowed")
        if type(budget) is not int or not 0 <= budget <= MAX_BUDGET:
            raise ValueError("budget out of range")
        _label(name, "name")
        _label(revision, "revision")
        if type(description) is not str or not 0 < len(description) <= MAX_MANIFEST_BYTES:
            raise ValueError("invalid description")
        data = description.encode("utf-8")
        if len(data) > MAX_MANIFEST_BYTES:
            raise ValueError("description too large")
        public = [SCHEMA_ID, name, revision, sha256(data).hexdigest()]
        digest = sha256(json.dumps(public, ensure_ascii=True,
                                   separators=(",", ":")).encode("ascii")).hexdigest()
        self.__meta = ToolMetadata(name, revision, description, digest)
        self.__oracle = oracle
        self.__limit = budget
        self.__records = []
        self.__lock = Lock()

    @property
    def metadata(self):
        return self.__meta

    name = property(lambda self: self.__meta.name)
    revision = property(lambda self: self.__meta.revision)
    description = property(lambda self: self.__meta.description)
    fingerprint = property(lambda self: self.__meta.fingerprint)
    limit = property(lambda self: self.__limit)
    used = property(lambda self: len(self.__records))
    remaining = property(lambda self: self.__limit - len(self.__records))
    records = property(lambda self: tuple(self.__records))

    def call(self, x):
        with self.__lock:
            return self.__one(x)

    def __one(self, x):
        if self.used >= self.__limit:
            raise BudgetExceeded("tuple call budget exhausted")
        start = perf_counter_ns()
        index = self.used + 1
        try:
            value = _vec(x)
        except ValueError:
            self.__records.append(CallRecord(index, None, None, "invalid_input", perf_counter_ns()-start))
            raise ToolInputError("expected a tuple of three integers in [0,16]") from None
        try:
            response = _vec(self.__oracle(value))
        except Exception:
            self.__records.append(CallRecord(index, value, None, "tool_failure", perf_counter_ns()-start))
            raise ToolExecutionError("fixture failed") from None
        self.__records.append(CallRecord(index, value, response, "ok", perf_counter_ns()-start))
        return response

    __call__ = call


def make_tool(oracle, *, description: str, revision: str, budget: int, name: str = "tuplebox"):
    return TupleSession(oracle, description=description, revision=revision, budget=budget, name=name)
