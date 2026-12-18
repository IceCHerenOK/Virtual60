"""V30.6 local integration engine for a single public synthetic fixture.

Learning uses the frozen V30.5 candidate catalog and active probing. This module
has no filesystem, network, OS tool dispatch, or dynamic code evaluation.
Persistence and atomic verification commits belong to the separate state adapter.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..v305 import ast, evidence, policies
from ..v305.polynomial import FIXED_SCHEDULE

SOURCE = "public-ternary-demo"
REVISION = "public-1"
DEMO = "demo"
FAULT = "demo-fault"
FIXTURES = (DEMO,FAULT)
AUDIT_POINT = (2,2,2)
ACQUISITION_POOL = FIXED_SCHEDULE
MAX_BUDGET = 9
Point = tuple[int, int, int]
Observation = tuple[Point, int]


class EngineError(ValueError):
    """Stable status for malformed/unsupported demo requests."""
    def __init__(self,status,reason):
        self.status = status
        super().__init__(f"{status}: {reason}")


@dataclass(frozen=True, slots=True)
class ProbeStep:
    index: int
    point: Point
    value: int
    n_candidates_before: int
    n_candidates_after: int

    candidates_before = property(lambda self: self.n_candidates_before)
    candidates_after = property(lambda self: self.n_candidates_after)


@dataclass(frozen=True, slots=True)
class ArtifactDraft:
    """Inputs for the original V30.5 artifact writer; no bytes written here."""
    source: str
    revision: str
    prior_kind: str
    codec: str
    payload: ast.AST
    observations: tuple[Observation, ...]


@dataclass(frozen=True, slots=True)
class LearnResult:
    status: str
    trace: tuple[ProbeStep, ...]
    candidate_count: int
    artifact: ArtifactDraft | None
    observations: tuple[Observation, ...]
    source: str = SOURCE
    revision: str = REVISION

    probe_count = property(lambda self: len(self.observations))


@dataclass(frozen=True, slots=True)
class VerifyResult:
    point: Point
    value: int
    predicted: int | None
    fixture: str
    source: str
    revision: str
    expected_sha256: str
    comparison: str
    prediction_status: str

    probe_count = property(lambda self: 1)


def _fixture(token):
    if type(token) is not str or token not in FIXTURES:
        raise EngineError("unknown_fixture","choose a public synthetic demo")


def _point(x):
    if (type(x) not in (tuple,list) or len(x) != 3
            or any(type(v) is not int or v not in (0,1,2) for v in x)):
        raise EngineError("invalid_point","expected a triple of ternary integers")
    return tuple(x)


def _measure(fixture, x):
    # This fixture is independent of the AST that may be learned: the learner
    # sees only the returned scalar at each chosen, allowlisted input.
    a,b,c = x
    y = ((a+b)*c) % 3
    return (y+1) % 3 if fixture == FAULT and x == AUDIT_POINT else y


def learn(fixture=DEMO, *, budget=MAX_BUDGET):
    """Run exactly budget distinct in-pool observations; build only a singleton."""
    _fixture(fixture)
    if fixture != DEMO:
        raise EngineError("audit_only_fixture","controlled fault may only be used to verify")
    if type(budget) is not int or not 0 <= budget <= MAX_BUDGET:
        raise EngineError("invalid_budget","expected an integer budget in [0,9]")
    catalogue = ast.catalog()
    candidates = tuple(catalogue)
    rows, trace = (), []
    for i in range(1,budget+1):
        p = policies.active_probe(candidates,rows,pool=ACQUISITION_POOL)
        if p not in ACQUISITION_POOL or p == AUDIT_POINT or p in dict(rows):
            raise EngineError("internal_error","invalid acquisition policy response")
        y = _measure(fixture,p)
        rows += ((p,y),)
        revised = policies.filter_candidates(candidates,rows)
        trace.append(ProbeStep(i,p,y,len(candidates),len(revised)))
        candidates = revised
    if len(candidates) == 1:
        status = "conditional_within_DSL"
        draft = ArtifactDraft(SOURCE,REVISION,status,"ast",catalogue[candidates[0]],rows)
    else:
        status = "ambiguous" if candidates else "contradiction"
        draft = None
    return LearnResult(status,tuple(trace),len(candidates),draft,rows)


def verify(procedure, fixture=DEMO, point=AUDIT_POINT) -> VerifyResult:
    """Take one new measurement; caller commits using the receipt SHA binding."""
    if type(procedure) is not evidence.Procedure:
        raise EngineError("invalid_state","expected a loaded V30.5 procedure")
    if (procedure.source,procedure.revision) != (SOURCE,REVISION):
        raise EngineError("stale","procedure belongs to a different source or revision")
    _fixture(fixture)
    x = _point(point)
    if fixture == FAULT and x != AUDIT_POINT:
        raise EngineError("audit_only_fixture","fault fixture restricted to reserved point (2,2,2)")
    if x in dict(procedure.observations):
        raise EngineError("already_observed","cannot replace or recount an existing measurement")
    before = procedure.query(x)
    actual = _measure(fixture,x)
    comparison = ("no_prediction" if before.value is None else
                  "match" if before.value == actual else "mismatch")
    return VerifyResult(x,actual,before.value,fixture,SOURCE,REVISION,
                        procedure.sha256,comparison,before.status)
