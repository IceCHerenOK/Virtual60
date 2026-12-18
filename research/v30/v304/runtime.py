"""V30.4 sealed, in-process arithmetic fixtures and phase-separated counters.

The evaluator owns the world and all 27 V302 sessions. A planner process should
receive only the public catalog, certified observations, and a narrow request for
an additional category. Python attribute privacy is not a security sandbox.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from threading import Lock
from types import MappingProxyType

from ..v30.runtime import (
    BudgetExceeded, CallRecord, ToolExecutionError, ToolInputError, Vec, _label,
)
from ..v302.identify import PROBES, certify
from ..v302.runtime import make_oracle, make_probe_session

POINTS = tuple(product(range(3), repeat=3))
DIAGONAL = ((0,0,0),(1,1,1),(2,2,2))
EXTRA_LIMIT = 2
Point = tuple[int, int, int]
Pair = tuple[Vec, Vec]


class PhaseError(RuntimeError):
    """The operation cannot run in the current evaluator phase."""


def _is_point(value):
    return (type(value) is tuple and len(value) == 3
            and all(type(i) is int and 0 <= i < 3 for i in value))


def _known_points(values):
    if (type(values) not in (tuple,list) or len(values) > len(POINTS)
            or any(not _is_point(p) for p in values) or len(set(values)) != len(values)):
        raise ValueError("invalid or duplicate category in allowlist")
    return tuple(values)


@dataclass(frozen=True, slots=True)
class PublicHandle:
    category: Point
    handle_id: str
    revision: str


@dataclass(frozen=True, slots=True)
class WorldMetadata:
    family_id: str
    revision: str
    known_categories: tuple[Point, ...]
    handles: tuple[PublicHandle, ...]


@dataclass(frozen=True, slots=True)
class CategoryEvidence:
    index: int
    kind: str
    category: Point
    handle_id: str
    revision: str
    observations: tuple[Pair, ...]
    permutation: Point | None
    status: str
    calls: tuple[CallRecord, ...]


class World:
    """Acquire three diagonal categories, at most two extras, then only audit."""

    __slots__ = ("__tools", "__public_ids", "__metadata", "__validation",
                 "__lock", "__records", "__seen", "__phase")

    def __init__(self, oracles, *, known_categories=DIAGONAL, validation_categories=None,
                 revision="r1", family_id="ternary"):
        _label(family_id, "family id")
        _label(revision, "revision")
        known = _known_points(known_categories)
        if set(known) != set(DIAGONAL):
            raise ValueError("known categories must be exactly the fixed diagonal")
        audit = (tuple(p for p in POINTS if p not in DIAGONAL)
                 if validation_categories is None else _known_points(validation_categories))
        if any(p in DIAGONAL for p in audit):
            raise ValueError("validation must be restricted to non-diagonal categories")
        if (type(oracles) not in (dict, MappingProxyType) or len(oracles) != len(POINTS)
                or any(not _is_point(p) for p in oracles) or set(oracles) != set(POINTS)):
            raise ValueError("need exactly 27 canonical synthetic category fixtures")

        # V302's factory enforces exact synthetic oracle type and does not probe.
        self.__tools = {p: make_probe_session(oracles[p], revision=revision) for p in POINTS}
        handles = tuple(PublicHandle(p, family_id+"-"+"".join(map(str,p)), revision) for p in POINTS)
        self.__metadata = WorldMetadata(family_id, revision, DIAGONAL, handles)
        self.__public_ids = {h.category:h.handle_id for h in handles}
        self.__validation = frozenset(audit)
        self.__lock = Lock()
        self.__records = []
        self.__seen = set()
        self.__phase = "initial"

    metadata = property(lambda self: self.__metadata)
    records = property(lambda self: tuple(self.__records))
    phase = property(lambda self: self.__phase)

    def __count(self, kind, witness):
        if witness:
            return sum(c.status in ("ok","tool_failure") for r in self.__records
                       if r.kind == kind for c in r.calls)
        return sum(r.kind == kind for r in self.__records)

    initial_count = property(lambda self: self.__count("initial",False))
    query_count = property(lambda self: self.__count("probe",False))
    validation_count = property(lambda self: self.__count("validation",False))
    audit_count = validation_count
    initial_probe_count = property(lambda self: self.__count("initial",True))
    probe_count = property(lambda self: self.__count("probe",True))
    validation_probe_count = property(lambda self: self.__count("validation",True))
    audit_probe_count = validation_probe_count
    total_probe_count = property(lambda self: self.initial_probe_count+self.probe_count+
                                            self.validation_probe_count)
    remaining = property(lambda self: 0 if self.__phase == "audit" else EXTRA_LIMIT-self.query_count)

    def __run(self, kind, point):
        if not _is_point(point):
            raise ToolInputError("expected a canonical ternary category")
        if point in self.__seen:
            raise ToolInputError("category was already observed or attempted")
        if kind == "initial":
            if self.__phase != "initial":
                raise PhaseError("initial phase is closed")
            if point not in DIAGONAL:
                raise ToolInputError("initial observation is not on the fixed diagonal")
        elif kind == "probe":
            if self.__phase != "acquisition":
                raise PhaseError("complete initial acquisition before any extra category")
            if self.query_count >= EXTRA_LIMIT:
                raise BudgetExceeded("two additional categories already attempted")
        elif kind == "validation":
            if self.__phase != "audit":
                raise PhaseError("freeze the acquisition before auditing")
            if point not in self.__validation:
                raise ToolInputError("category not reserved for validation")

        session = self.__tools[point]
        self.__seen.add(point)
        permutation = None
        status = "failure"
        try:
            rows = tuple((w,session(w)) for w in PROBES)
            model = certify(rows)
            if model.status != "identified" or model.model is None:
                status = "contradiction"
                raise ToolExecutionError("could not certify synthetic category")
            permutation = tuple(model.model["perm"])
            status = "identified"
        finally:
            calls = session.records
            rows = tuple((r.x,r.y) for r in calls if r.status == "ok")
            out = CategoryEvidence(
                len(self.__records)+1, kind, point, self.__public_ids[point],
                self.__metadata.revision, rows, permutation, status, calls,
            )
            self.__records.append(out)
        if kind == "initial" and sum(r.status == "identified" and r.kind == "initial"
                                      for r in self.__records) == len(DIAGONAL):
            self.__phase = "acquisition"
        return out

    def initial(self, category) -> CategoryEvidence:
        with self.__lock:
            return self.__run("initial",category)

    def probe(self, category) -> CategoryEvidence:
        with self.__lock:
            return self.__run("probe",category)

    def freeze(self):
        """Close all future acquisition requests; an audit cannot reopen it."""
        with self.__lock:
            if self.__phase != "acquisition":
                raise PhaseError("complete initial acquisition before freezing; freeze once")
            self.__phase = "audit"

    def validate(self, category) -> CategoryEvidence:
        with self.__lock:
            return self.__run("validation", category)

    audit = validate


def make_world(oracles, *, known_categories=DIAGONAL, validation_categories=None,
               revision="r1", family_id="ternary") -> World:
    return World(oracles, known_categories=known_categories,
                 validation_categories=validation_categories,
                 revision=revision, family_id=family_id)
