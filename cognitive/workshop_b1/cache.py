"""Workshop B.1: exact lookup and validated geometric plan transfer.

History contains only (old_start, old_goal, old_plan); it discloses no oracle
rules. Candidate steps require a unanimous transition under current learned
domains. Remapping is finite cached-path fitting, not goal-directed search.
"""
from __future__ import annotations

from collections.abc import Mapping
from heapq import heappop, heappush
from itertools import count

from ..workshop_b0.learn import predict
from ..workshop_b0.world import Box, HANDLES, IDENTITY, Rule

_MAX_DEPTH = 6
_SIGNS = (-1, 1)


def _depth(value):
    if type(value) is not int or not 0 <= value <= _MAX_DEPTH:
        raise ValueError("max_steps must be an integer in [0,6]")
    return value


def _index_domains(domains):
    if not isinstance(domains, Mapping):
        raise ValueError("learned domains must be a mapping")
    out = {}
    for h, rules in domains.items():
        if type(h) is not str or h not in HANDLES:
            raise ValueError("unknown learned handle")
        if (type(rules) not in (tuple,list) or any(type(r) is not Rule for r in rules)
                or len(set(rules)) != len(rules)):
            raise ValueError("invalid or duplicate learned rules")
        if rules:
            out[h] = tuple(rules)
    return out


def _plan(value):
    return (type(value) is tuple and len(value) <= _MAX_DEPTH and
            all(type(step) is tuple and len(step) == 2 and
                type(step[0]) is str and step[0] in HANDLES and
                type(step[1]) is int and step[1] in _SIGNS for step in value))


def _entry(entry):
    if type(entry) not in (tuple,list) or len(entry) != 3:
        return None
    start, goal, plan = entry
    if type(start) is not Box or type(goal) is not Box or not _plan(plan):
        return None
    return start, goal, plan


def exact(start, goal, history):
    """Shortest literal hit, returned as a proposal (not a validity judgment)."""
    if type(start) is not Box or type(goal) is not Box:
        raise ValueError("expected exact start and goal Box")
    found = []
    for item in history:
        entry = _entry(item)
        if entry is not None and (entry[0],entry[1]) == (start,goal):
            found.append(entry[2])
    return min(found, key=lambda x:(len(x),x)) if found else None


def _axis(B, axis):
    return B[axis-1] if axis > 0 else -B[-axis-1]


def _multiply(A, B):
    """Compose the world-column orientation A after B."""
    return tuple(_axis(A, b) for b in B)


def _inverse(A):
    return tuple(next(i if v > 0 else -i for i,v in enumerate(A,1) if abs(v)==j)
                 for j in (1,2,3))


def _rotate(A, xyz):
    out = [0,0,0]
    for axis,value in zip(A,xyz):
        out[abs(axis)-1] = value if axis > 0 else -value
    return tuple(out)


def _difference(a, b):
    return tuple(x-y for x,y in zip(a,b))


def _add(a, b):
    return tuple(x+y for x,y in zip(a,b))


def _map_state(state, old, new, rotation, right):
    try:
        center = _add(new.center,_rotate(rotation,_difference(state.center,old.center)))
        half = _add(new.half,_difference(state.half,old.half))
        orient = _multiply(_multiply(rotation,state.orientation),right)
        return Box(center,half,orient)
    except ValueError:
        # Never clip a transformed path into valid geometry.
        return None


def _candidate_frames(old_start, new_start):
    inverse = _inverse(old_start.orientation)
    # Right multiplication keeps the old world-space turn at each step.
    # Left multiplication rotates the entire world-space motion, including
    # translations and turn axes. Local resize axis labels remain unchanged.
    right = (IDENTITY,_multiply(inverse,new_start.orientation))
    left = (_multiply(new_start.orientation,inverse),IDENTITY)
    return (right,) if right == left else (right,left)


def transfer(start, goal, domains, history, max_steps=6):
    """Return shortest validated transfer among these cached paths, not a proof of optimality.

    Counts logical transition attempts both on the source replay and while
    fitting target successors. The same candidate can still be revalidated
    and improved by bounded A*. No incomplete move is emitted.
    """
    cap = _depth(max_steps)
    if type(start) is not Box or type(goal) is not Box:
        raise ValueError("expected exact start and goal Box")
    known = _index_domains(domains)
    actions = tuple((h,d) for h in sorted(known) for d in _SIGNS)
    entries, examined, checks = [], 0, 0
    for item in history:
        examined += 1
        e = _entry(item)
        if e is not None and len(e[2]) <= cap:
            entries.append(e)
    # Transparent ordered traversal; shorter cached paths are preferred.
    entries.sort(key=lambda e:len(e[2]))
    matched_frames = 0

    def step(state, cmd):
        nonlocal checks
        if cmd[0] not in known:
            return None
        checks += 1
        certain, after = predict(known[cmd[0]],state,cmd[1])
        return after if certain else None

    def result(plan, states):
        return {"plan":plan,"states":states,"examined":examined,
                "matched_frames":matched_frames,"validation_transitions":checks}

    if start == goal:
        return result((),(start,))
    for old_start,old_goal,old_plan in entries:
        frames = tuple((r,t) for r,t in _candidate_frames(old_start,start)
                       if _map_state(old_goal,old_start,start,r,t) == goal)
        if not frames:
            continue
        matched_frames += len(frames)
        old_states = [old_start]
        for cmd in old_plan:
            nxt = step(old_states[-1],cmd)
            if nxt is None:
                break
            old_states.append(nxt)
        if len(old_states) != len(old_plan)+1 or old_states[-1] != old_goal:
            continue
        for r,t in frames:
            mapped = tuple(_map_state(s,old_start,start,r,t) for s in old_states)
            if None in mapped or mapped[0] != start or mapped[-1] != goal:
                continue
            plan = []
            for old_cmd,here,want in zip(old_plan,mapped,mapped[1:]):
                preferred = (old_cmd,(old_cmd[0],-old_cmd[1]))
                alternatives = (*preferred,*(cmd for cmd in actions if cmd not in preferred))
                cmd = next((a for a in alternatives if step(here,a) == want),None)
                if cmd is None:
                    break
                plan.append(cmd)
            if len(plan) == len(old_plan):
                return result(tuple(plan),mapped)
    return result(None,None)


def greedy(start, goal, domains, *, max_steps=6, max_expansions=20_000):
    """Greedy best-first by the same admissible h, not an optimality claim."""
    from .search import MAX_EXPANSIONS, h

    expanded = transitions = 0
    lower, unresolved = None, False

    def report(status, plan=None, states=None, optimal=False, reason=None):
        return {"status":status,"plan":plan,"states":states,"expanded":expanded,
                "transitions":transitions,"heuristic":lower,"optimal":optimal,
                "incumbent_status":"absent","incumbent_used":False,"incumbent_transitions":0,
                "incomplete_domains":unresolved,"reason":reason}

    if (type(start) is not Box or type(goal) is not Box or type(max_expansions) is not int
            or not 0 <= max_expansions <= MAX_EXPANSIONS):
        return report("invalid",reason="invalid_box_or_budget")
    try:
        cap = _depth(max_steps)
    except ValueError:
        return report("invalid",reason="invalid_box_or_budget")
    try:
        known = _index_domains(domains)
    except ValueError:
        return report("invalid",reason="invalid_domains")
    actions = tuple((handle,d) for handle in sorted(known) for d in _SIGNS)
    lower = h(start,goal)
    unresolved = len(known) < len(HANDLES) or any(len(rules) != 1 for rules in known.values())
    if start == goal:
        return report("plan",(),(start,),True)
    if lower > cap:
        return report("no_path",reason="lower_bound_exceeds_horizon")
    ranks = count()
    best = {start:0}
    queue = [(lower,0,next(ranks),start,(),(start,))]
    while queue:
        _,depth,_,current,plan,states = heappop(queue)
        if best.get(current) != depth:
            continue
        if current == goal:
            return report("plan",plan,states,len(plan) == lower)
        if expanded >= max_expansions:
            return report("budget",reason="expansion_budget_exhausted")
        expanded += 1
        for handle,d in actions:
            transitions += 1
            unanimous,after = predict(known[handle],current,d)
            if not unanimous:
                unresolved = True
                continue
            if after is None or depth+1 >= best.get(after,cap+1):
                continue
            remaining = h(after,goal)
            if depth+1+remaining > cap:
                continue
            best[after] = depth+1
            heappush(queue,(remaining,depth+1,next(ranks),after,
                            (*plan,(handle,d)),(*states,after)))
    return report("no_safe_path" if unresolved else "no_path",reason="exhausted_learned_horizon")
