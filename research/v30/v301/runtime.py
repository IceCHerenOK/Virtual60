"""V30.1 synthetic operators with a shared execution-only call budget.

Keep fixture handles and private V30 single-tool sessions on the evaluator side of
any process boundary. A planning worker should receive plain public metadata only;
the parent may expose call(op, x) over a local, narrow protocol. Python object
privacy itself is not a security sandbox. No socket, file, shell or real tools here.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from threading import Lock
from time import perf_counter_ns
from types import MappingProxyType

from ..v30.knowledge import make_manifest
from ..v30.runtime import (
    BudgetExceeded, ToolExecutionError, ToolInputError, ToolMetadata, Vec, make_tool,
)

OPS = ("op1", "op2", "op3")
MAX_SEQUENCE_CALLS = 5


class ToolVersionError(RuntimeError):
    """Expected binding no longer matches; no oracle or execution budget used."""


def _is_op(name: object) -> bool:
    return type(name) is str and name in OPS


class _Handle:
    """Privileged fixture handle; do not send to the planning worker."""
    __slots__ = ("__oracle", "__metadata")

    def __init__(self, name, oracle, *, description=None, revision):
        if not _is_op(name):
            raise ValueError("unrecognized synthetic operator")
        manifest = make_manifest(name, revision)
        if description is not None and (type(description) is not str or description != manifest):
            raise ValueError("expected canonical V30 metadata for this operator version")
        self.__oracle = oracle
        self.__metadata = make_tool(
            oracle, name=name, description=manifest, revision=revision, budget=0,
        ).metadata

    @property
    def metadata(self) -> ToolMetadata:
        return self.__metadata

    def _single_fixture_session(self, *, budget):
        m = self.__metadata
        return make_tool(
            self.__oracle, name=m.name, description=m.description,
            revision=m.revision, budget=budget,
        )


def make_handle(name, oracle, *, description=None, revision):
    """Register one built-in synthetic fixture under its canonical public label."""
    return _Handle(name, oracle, description=description, revision=revision)


def calibration_tool(handle, *, budget=4):
    """Return one independent V30 calibration session, without sequence access."""
    if type(handle) is not _Handle:
        raise TypeError("expected a registered synthetic handle")
    return handle._single_fixture_session(budget=budget)


@dataclass(frozen=True, slots=True)
class SequenceRecord:
    index: int
    operator: str | None
    x: Vec | None
    y: Vec | None
    status: str
    elapsed_ns: int


class SequenceSession:
    """Sequence-execution session shared by all three allowlisted operators."""
    __slots__ = ("__metadata", "__tools", "__records", "__gates", "__lock", "__limit")

    def __init__(self, handles, *, budget=MAX_SEQUENCE_CALLS):
        if type(budget) is not int or not 0 <= budget <= MAX_SEQUENCE_CALLS:
            raise ValueError("execution budget must be an integer in [0,5]")
        if (type(handles) not in (dict, MappingProxyType)
                or len(handles) != len(OPS) or any(not _is_op(name) for name in handles)):
            raise ValueError("exactly op1, op2 and op3 are required")
        if any(type(handles[name]) is not _Handle or handles[name].metadata.name != name
               for name in OPS):
            raise ValueError("each mapping entry must match its registered handle")
        self.__metadata = MappingProxyType({name: handles[name].metadata for name in OPS})
        # The V30 sessions enforce their own validation; the outer ledger is the
        # only shared execution limit. No indexed API exposes inner sessions.
        self.__tools = {name: handles[name]._single_fixture_session(budget=budget)
                        for name in OPS}
        self.__records = []
        self.__limit = budget
        self.__lock = Lock()
        self.__gates = MappingProxyType({name: partial(self.call, name) for name in OPS})

    metadata = property(lambda self: self.__metadata)
    gates = property(lambda self: self.__gates)
    records = property(lambda self: tuple(self.__records))
    used = property(lambda self: len(self.__records))
    remaining = property(lambda self: self.__limit - len(self.__records))
    limit = property(lambda self: self.__limit)

    def call(self, operator, x, *, expected_revision=None, expected_fingerprint=None) -> Vec:
        with self.__lock:
            meta = self.__metadata[operator] if _is_op(operator) else None
            if meta is not None:
                if ((expected_revision is not None
                     and (type(expected_revision) is not str or expected_revision != meta.revision))
                    or (expected_fingerprint is not None
                        and (type(expected_fingerprint) is not str
                             or expected_fingerprint != meta.fingerprint))):
                    # Old declared versions must fail without an admitted call, even
                    # when the client has exhausted the execution budget.
                    raise ToolVersionError("operator binding mismatch")
            if self.used >= self.__limit:
                raise BudgetExceeded("shared sequence budget exhausted")
            index = self.used + 1
            if meta is None:
                start = perf_counter_ns()
                self.__records.append(
                    SequenceRecord(index, None, None, None, "invalid_operator",
                                   perf_counter_ns() - start),
                )
                raise ToolInputError("unrecognized synthetic operator")
            tool = self.__tools[meta.name]
            before = tool.used
            try:
                return tool(x)
            finally:
                # The V30 ledger records all admitted calls, including failures.
                # If an unrelated interruption precedes admission, do not replay
                # or attribute a previous record to this attempt.
                if tool.used > before:
                    rec = tool.records[-1]
                    self.__records.append(
                        SequenceRecord(index, meta.name, rec.x, rec.y, rec.status, rec.elapsed_ns),
                    )

    __call__ = call


def make_sequence(handles, *, budget=MAX_SEQUENCE_CALLS):
    return SequenceSession(handles, budget=budget)
