"""Checked execution of a precomputed one-Box Workshop B.1 plan.

The planner's predictions are not evidence. Compare each actual callback
result with the precommitted next state before attempting another step.
The callback is the only external operation; there is no query to a hidden
rule map, no extra final probe, no replanning, and no blind rollback.
"""
from collections.abc import Mapping
from dataclasses import dataclass

from ..workshop_b0.world import Box,HANDLES,RULES,apply_rule

MAX_STEPS=64


@dataclass(frozen=True,slots=True)
class Step:
    index: int
    handle: str
    direction: int
    before: Box
    expected: Box
    actual: Box | None
    status: str


@dataclass(frozen=True,slots=True)
class ExecutionResult:
    status: str
    calls: int
    trace: tuple[Step,...]
    last_actual: Box | None
    failed_step: int | None
    reason: str | None
    state_known: bool
    false_conditional: bool


def _is_box(x):
    if type(x) is not Box:
        return False
    try:
        # Handles even unsafe process-local construction that bypassed
        # Box.__post_init__; no dynamic code or special comparison methods.
        Box(x.center,x.half,x.orientation)
    except (ValueError,TypeError,AttributeError):
        return False
    return True


def _label(x):
    return type(x) is str and 1<=len(x)<=128 and x.isprintable() and x==x.strip()


def _scope(scope):
    if scope is None:
        return None
    if isinstance(scope,Mapping):
        if not {"workspace","revision"}<=set(scope) or len(scope)>8:
            raise ValueError("invalid scope mapping")
        if not all(_label(k) and _label(v) for k,v in scope.items()):
            raise ValueError("invalid scope labels")
        return tuple(sorted(scope.items()))
    if type(scope) in (tuple,list) and len(scope)==2 and all(_label(x) for x in scope):
        return (("revision",scope[1]),("workspace",scope[0]))
    if _label(scope):
        return (("opaque",scope),)
    raise ValueError("invalid scope token")


def _actions(plan):
    output=[]
    for action in plan:
        if type(action) not in (tuple,list) or len(action)!=2:
            return None
        h,d=action
        if type(h) is not str or h not in HANDLES or type(d) is not int or d not in (-1,1):
            return None
        output.append((h,d))
    return tuple(output)


def execute(start,goal,plan,states,act,*,expected_scope=None,actual_scope=None,budget=None):
    """Call act(handle, before_box, direction) at most once per checked step.

    A known None reply is the public blocked-action outcome, not success.
    Transport/missing replies should raise or return an invalid reply object;
    they leave the current state unknown. A Box mismatch establishes the last
    actual Box but does not permit further actions. Each callback invocation
    counts, even malformed replies or exceptions. A declared scope mismatch
    or impossible-to-complete budget is rejected before the first callback.
    """
    trace=[]
    current=None
    def report(status,reason=None,failed=None,*,known=True,wrong=False):
        return ExecutionResult(status,len(trace),tuple(trace),current,failed,reason,known,wrong)

    if not (_is_box(start) and _is_box(goal)):
        return report("invalid","invalid_start_or_goal",known=False)
    current=start
    try:
        pinned=_scope(expected_scope)
        observed=_scope(actual_scope)
    except ValueError:
        return report("invalid","invalid_declared_scope")
    if pinned!=observed:
        return report("stale","declared_scope_mismatch")
    if start==goal:
        return report("verified")
    limit=MAX_STEPS if budget is None else budget
    if type(limit) is not int or not 0<=limit<=MAX_STEPS:
        return report("invalid","invalid_call_budget")
    if not callable(act) or type(plan) not in (tuple,list) or type(states) not in (tuple,list):
        return report("invalid","invalid_plan_or_callback")
    if len(plan)>MAX_STEPS or len(plan)>limit:
        return report("budget","plan_exceeds_call_budget")
    actions=_actions(plan)
    predicted=tuple(states) if len(states)<=MAX_STEPS+1 else ()
    if (actions is None or not actions or len(predicted)!=len(actions)+1
            or not all(_is_box(x) for x in predicted)
            or predicted[0]!=start or predicted[-1]!=goal):
        return report("invalid","invalid_action_or_prediction_path")

    # Public-grammar structural validation only; this deliberately does not
    # know which Rule any opaque handle actually implements.
    for i,(_,d) in enumerate(actions,1):
        a,b=predicted[i-1:i+1]
        if not any(apply_rule(a,r,d)==b for r in RULES):
            return report("invalid","prediction_not_one_grammar_step",i)

    for i,(h,d) in enumerate(actions,1):
        if i>1:
            try:
                unchanged=_scope(actual_scope)==pinned
            except ValueError:
                unchanged=False
            if not unchanged:
                return report("stale","declared_scope_changed",i)
        expected=predicted[i]
        before=current
        try:
            actual=act(h,before,d)
        except Exception:
            trace.append(Step(i,h,d,before,expected,None,"callback_failed"))
            return report("failed","callback_exception",i,known=False)
        if actual is None:
            trace.append(Step(i,h,d,before,expected,None,"blocked"))
            return report("drift","observed_blocked_action",i,wrong=True)
        if not _is_box(actual):
            trace.append(Step(i,h,d,before,expected,None,"invalid_reply"))
            return report("invalid","malformed_callback_reply",i,known=False)
        current=actual
        if actual!=expected:
            trace.append(Step(i,h,d,before,expected,actual,"mismatch"))
            return report("drift","observed_state_mismatch",i,wrong=True)
        trace.append(Step(i,h,d,before,expected,actual,"matched"))

    # No extra callback: the final executed step already provided the actual
    # Box. Preflight makes the last predicted Box the supplied goal.
    if current==goal:
        return report("verified")
    return report("drift","goal_mismatch",len(actions),wrong=True)
