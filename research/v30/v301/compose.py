"""Deterministic bounded composition of learned *synthetic* tuple moves.

The planner receives only public constraints and induced V30 models, never a
tool or hidden answers. The executor receives a complete frozen plan plus
explicitly scoped call gates; it never learns, repairs or replans mid-flight.
The caller is responsible for matching models to the active tool bindings.
"""
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass

from ..v30.runtime import BudgetExceeded
from ..v30.skills import predict, validate_model

from .runtime import ToolVersionError

ACTIONS = ("op1", "op2", "op3")
HORIZON = 5
Vec = tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class Step:
    action: str
    before: Vec
    after: Vec


@dataclass(frozen=True, slots=True)
class PlanResult:
    status: str
    trace: tuple[Step, ...]
    start: Vec | None
    goal: Vec | None
    expanded: int
    discovered: int
    max_steps: int | None
    forbidden: frozenset[Vec]


@dataclass(frozen=True, slots=True)
class ExecResult:
    status: str
    attempts: int
    verified_steps: int
    final: Vec | None
    trace: tuple[Step, ...]
    action: str | None = None
    expected: Vec | None = None
    actual: Vec | None = None


def _vec(value):
    if (type(value) in (tuple, list) and len(value) == 3 and
            all(type(v) is int and 0 <= v < 17 for v in value)):
        return tuple(value)
    return None


def _limit(value):
    return type(value) is int and 0 <= value <= HORIZON


def _blocked(forbidden):
    if type(forbidden) not in (tuple, list, set, frozenset) or len(forbidden) > 17**3:
        raise ValueError("invalid bounded forbidden set")
    result = set()
    for item in forbidden:
        state = _vec(item)
        if state is None:
            raise ValueError("invalid forbidden state")
        result.add(state)
    return frozenset(result)


def plan(start, goal, models, max_steps, forbidden=(), *, node_budget=None):
    """Shortest legal trace; ties use lexical order op1, op2, op3.

    Forbidden states are illegal only as strict intermediates. Each unique
    expandable state charges one unit of the optional search budget. A fully
    scanned bounded horizon with no path is not a budget interruption.
    """
    s, g = _vec(start), _vec(goal)
    horizon = max_steps if _limit(max_steps) else None
    blocked = frozenset()
    expanded = discovered = 0

    def result(status, path=()):
        return PlanResult(status, path, s, g, expanded, discovered, horizon, blocked)

    if s is None or g is None or horizon is None or (
        node_budget is not None and (type(node_budget) is not int or node_budget < 0)
    ):
        return result("invalid_request")
    try:
        blocked = _blocked(forbidden)
    except ValueError:
        return result("invalid_request")

    discovered = 1
    if s == g:
        return result("already_at_goal")
    if horizon == 0:
        return result("no_path")
    if not isinstance(models, Mapping) or set(models) != set(ACTIONS):
        return result("invalid_model")
    if not all(validate_model(models[op]) for op in ACTIONS):
        return result("invalid_model")
    frozen = {op: {key: tuple(models[op][key]) for key in ("perm", "a", "b")}
              for op in ACTIONS}

    # FIFO expansion plus first-visit parent links suffices because the
    # state itself is the entire transition/constraint context.
    front = deque([(s, 0)])
    parent = {s: None}
    while front:
        x, depth = front.popleft()
        if depth == horizon:
            break
        if node_budget is not None and expanded >= node_budget:
            return result("budget_unresolved")
        expanded += 1
        for op in ACTIONS:
            y = predict(frozen[op], x)
            if y in parent or (y in blocked and y != g):
                continue
            parent[y] = Step(op, x, y)
            discovered += 1
            if y == g:
                route = []
                z = y
                while (step := parent[z]) is not None:
                    route.append(step)
                    z = step.before
                return result("planned", tuple(reversed(route)))
            front.append((y, depth + 1))
    return result("no_path")


def _complete(route):
    # Reject even structurally forged dataclasses before any gate call.
    if (type(route) is not PlanResult or route.status not in ("planned", "already_at_goal")
            or type(route.trace) is not tuple or not _limit(route.max_steps)
            or type(route.forbidden) is not frozenset):
        return False
    if (type(route.start) is not tuple or _vec(route.start) is None
            or type(route.goal) is not tuple or _vec(route.goal) is None
            or any(type(v) is not tuple or _vec(v) is None for v in route.forbidden)):
        return False
    if route.status == "already_at_goal":
        return not route.trace and route.start == route.goal
    if route.start == route.goal or not 1 <= len(route.trace) <= route.max_steps:
        return False
    current = route.start
    visited = {current}
    for i, step in enumerate(route.trace):
        if (type(step) is not Step or type(step.action) is not str or step.action not in ACTIONS
                or type(step.before) is not tuple or _vec(step.before) is None
                or step.before != current or type(step.after) is not tuple
                or _vec(step.after) is None or step.after in visited):
            return False
        current = step.after
        if i < len(route.trace) - 1 and (current == route.goal or current in route.forbidden):
            return False
        visited.add(current)
    return current == route.goal


def execute(route, gates, *, budget=5):
    """Verify every step against the frozen prediction, with no replanning.

    'trace' is exactly the verified prefix. On mismatch, 'final' is the
    latest observed state and action/expected/actual identify the one step
    needing investigation; no further actions are admitted.
    """
    if not _limit(budget) or not _complete(route):
        return ExecResult("invalid_plan", 0, 0, None, ())
    current = route.start
    if not route.trace:
        return ExecResult("ok", 0, 0, current, ())
    if len(route.trace) > budget:
        return ExecResult("budget_unresolved", 0, 0, current, ())
    if not isinstance(gates, Mapping):
        return ExecResult("invalid_plan", 0, 0, current, ())
    try:
        # Snapshot once, so a failed preflight does not leave a partial action.
        allowed = {op: gates[op] for op in ACTIONS if any(s.action == op for s in route.trace)}
    except KeyError:
        return ExecResult("invalid_plan", 0, 0, current, ())
    if not all(callable(gate) for gate in allowed.values()):
        return ExecResult("invalid_plan", 0, 0, current, ())

    attempts = 0
    done = []
    for step in route.trace:
        attempts += 1
        try:
            actual = _vec(allowed[step.action](current))
        except BudgetExceeded:
            return ExecResult("budget_unresolved", attempts-1, len(done), current, tuple(done),
                              step.action, step.after)
        except ToolVersionError:
            return ExecResult("stale", attempts-1, len(done), current, tuple(done),
                              step.action, step.after)
        except Exception:
            return ExecResult("gate_error", attempts, len(done), current, tuple(done),
                              step.action, step.after)
        if actual is None:
            return ExecResult("gate_error", attempts, len(done), current, tuple(done),
                              step.action, step.after)
        if actual != step.after:
            return ExecResult("mismatch", attempts, len(done), actual, tuple(done),
                              step.action, step.after, actual)
        current = actual
        done.append(step)
    # Complete preflight and per-step checks imply this, but never let a
    # success depend solely on the declared result status or predicted goal.
    if current != route.goal:
        return ExecResult("mismatch", attempts, len(done), current, tuple(done),
                          route.trace[-1].action, route.goal, current)
    return ExecResult("ok", attempts, len(done), current, tuple(done))
