"""Single-operation calibration for Virtual60 V30.1.

This layer can call only fresh frozen V30 tuple sessions, one per named
operation. It receives no goals, transition constraints, sequence evaluator,
held-out fixtures, or tool parameters. Save the same result.records in both
the raw-history and compiled-skill banks; do not calibrate them separately.
"""
from collections.abc import Mapping
from dataclasses import dataclass

from ..v30.runtime import BudgetExceeded, ToolExecutionError, ToolInputError, TupleSession
from ..v30.skills import induce, learn

OP_NAMES = ("op1", "op2", "op3")
CALLS_PER_OP = 3
ACQUISITION_CALLS = len(OP_NAMES) * CALLS_PER_OP

Vec = tuple[int, int, int]
Observation = tuple[Vec, Vec]


@dataclass(frozen=True, slots=True)
class AcquiredOperation:
    name: str
    version: str
    fingerprint: str
    observations: tuple[Observation, ...]
    observations_sha256: str
    _coefficients: tuple[Vec, Vec, Vec]  # ordered perm/a/b, not raw samples

    @property
    def model(self):
        return {key: list(value) for key, value in zip(("perm", "a", "b"), self._coefficients)}


@dataclass(frozen=True, slots=True)
class AcquisitionResult:
    status: str
    calls: int
    records: tuple[AcquiredOperation, ...]


def acquire(sessions, budget=ACQUISITION_CALLS):
    """Run at most nine accounted, isolated probes. Fail closed as a batch.

    Learned records are returned only if every op is uniquely identified.
    Insufficient allocated or per-op budgets are rejected before probing;
    prior calls on a calibration session are likewise rejected. Budget is a
    ceiling, not a target. For this published grammar all three deterministic
    informative probes are necessary from an empty history.
    """
    def fail(status, calls=0):
        return AcquisitionResult(status, calls, ())

    if type(budget) is not int or budget < 0:
        return fail("invalid_budget")
    if not isinstance(sessions, Mapping) or set(sessions) != set(OP_NAMES):
        return fail("invalid_sessions")
    tools = tuple(sessions[name] for name in OP_NAMES)
    if len({id(tool) for tool in tools}) != len(tools):
        return fail("invalid_sessions")
    if any(type(tool) is not TupleSession or tool.name != name or tool.used
           for name, tool in zip(OP_NAMES, tools)):
        return fail("invalid_sessions")
    if budget < ACQUISITION_CALLS or any(tool.remaining < CALLS_PER_OP for tool in tools):
        return fail("budget")

    def calls():
        return sum(tool.used for tool in tools)

    learned = []
    for name, tool in zip(OP_NAMES, tools):
        try:
            answer = learn(tool, max_calls=CALLS_PER_OP)
        except BudgetExceeded:
            return fail("budget", calls())
        except (ToolExecutionError, ToolInputError, ValueError):
            return fail("tool_error", calls())
        if answer["status"] != "identified":
            return fail(answer["status"], calls())
        rows = tuple(answer["observations"])
        # Audit actual admitted calls against exactly the data handed to both
        # stores. Extra calls, failures, or a mismatched transcript disqualify.
        records = tool.records
        if (len(rows) != CALLS_PER_OP or len(records) != CALLS_PER_OP
                or answer["calls"] != CALLS_PER_OP
                or any(record.status != "ok" for record in records)
                or rows != tuple((record.x, record.y) for record in records)):
            return fail("nonisolated_session", calls())
        model = answer["model"]
        learned.append(AcquiredOperation(
            name, tool.revision, tool.fingerprint, rows,
            answer["evidence"]["observations_sha256"],
            tuple(tuple(model[key]) for key in ("perm", "a", "b")),
        ))
    if calls() != ACQUISITION_CALLS:
        return fail("nonisolated_session", calls())
    return AcquisitionResult("identified", calls(), tuple(learned))


def reconstruct(records):
    """Independent raw replay: read only raw observations, then the same solver."""
    mapping = {}
    for record in records:
        if record.name not in OP_NAMES or record.name in mapping:
            raise ValueError("invalid operation history set")
        answer = induce(record.observations)
        if answer["status"] != "identified":
            raise ValueError("history does not uniquely identify operation")
        if answer["evidence"]["observations_sha256"] != record.observations_sha256:
            raise ValueError("observations differ from acquired evidence")
        mapping[record.name] = answer["model"]
    if set(mapping) != set(OP_NAMES):
        raise ValueError("incomplete operation history set")
    return mapping
