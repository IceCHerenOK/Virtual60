"""B.1 bounded exact A* with only learned B.0 unanimous transitions.

Planning is a pure computation, never an instrument call. The caller must
validate domain provenance and turn missing/revoked commands into empty
domains. A returned path is conditional on the supplied rule family; execution
must independently check every expected state. B.0 is not modified.
"""
from collections import deque
from functools import lru_cache
from heapq import heappop, heappush
from itertools import count
from types import MappingProxyType

from ..workshop_b0.learn import predict
from ..workshop_b0.world import Box, Rule, RULES, HANDLES, ORIENTATIONS

MAX_STEPS = 6
MAX_EXPANSIONS = 20_000
_DIRECTIONS = (-1,1)
_RULE_ORDER = {rule:i for i,rule in enumerate(RULES)}


@lru_cache(maxsize=1)
def _rotation_distances():
    """Relaxation: all abstract signed world turns, regardless of learned map."""
    neighbours = {}
    for orientation in ORIENTATIONS:
        b = Box((0,0,0),(1,1,1),orientation)
        sides = []
        for axis in range(3):
            domain = (Rule("turn",axis,1,"world"),)
            for direction in _DIRECTIONS:
                valid,next_box = predict(domain,b,direction)
                if not valid or next_box is None:
                    raise AssertionError("B.0 abstract orientation graph is invalid")
                sides.append(next_box.orientation)
        neighbours[orientation] = tuple(sides)
    distances = {}
    for origin in ORIENTATIONS:
        dst = {origin:0}
        queue = deque([origin])
        while queue:
            pair = queue.popleft()
            for at in neighbours[pair]:
                if at not in dst:
                    dst[at] = dst[pair]+1
                    queue.append(at)
        if len(dst)!=len(ORIENTATIONS):
            raise AssertionError("B.0 abstract orientation graph is disconnected")
        distances[origin] = dst
    return distances


def _l1(x,y):
    return sum(abs(a-b) for a,b in zip(x,y))


def h(box: Box, goal: Box) -> int:
    """Admissible and consistent: each action changes only one summand."""
    if type(box) is not Box or type(goal) is not Box:
        raise ValueError("heuristic requires checked Box values")
    return (_l1(box.center,goal.center) + _l1(box.half,goal.half)
            + _rotation_distances()[box.orientation][goal.orientation])


def _map(domains):
    if (type(domains) not in (dict,MappingProxyType)
            or any(type(name) is not str or name not in HANDLES for name in domains)):
        raise ValueError("expected a bounded map of learned command handles")
    known = {}
    for name in HANDLES:
        rows = domains.get(name,())
        if (type(rows) is not tuple or len(rows)>len(RULES)
                or any(type(rule) is not Rule or rule not in _RULE_ORDER for rule in rows)
                or len(set(rows))!=len(rows)):
            raise ValueError("invalid learned domain")
        known[name] = tuple(sorted(rows,key=_RULE_ORDER.__getitem__))
    return known


def _actions(plan,bound):
    if type(plan) is not tuple or len(plan)>bound:
        return None
    if any(type(s) is not tuple or len(s)!=2 or type(s[0]) is not str
           or s[0] not in HANDLES or type(s[1]) is not int or s[1] not in _DIRECTIONS
           for s in plan):
        return None
    return plan


def _trace(start,plan,domains,max_steps):
    """Pure revalidation, with admitted prediction counts for replay accounting."""
    plan = _actions(plan,max_steps)
    if plan is None:
        return None,0,"invalid"
    states = [start]
    attempts = 0
    for name,direction in plan:
        if not domains[name]:
            return None,attempts,"unknown"
        attempts += 1
        agreed,nxt = predict(domains[name],states[-1],direction)
        if not agreed:
            return None,attempts,"ambiguous"
        if nxt is None:
            return None,attempts,"blocked"
        states.append(nxt)
    return tuple(states),attempts,"verified"


def simulate(start: Box, plan: tuple, domains: dict) -> tuple[Box,...] | None:
    """Return all predicted states including start, or None without guessing."""
    if type(start) is not Box:
        return None
    try:
        table = _map(domains)
    except ValueError:
        return None
    states,_,_ = _trace(start,plan,table,MAX_STEPS)
    return states


def astar(start: Box, goal: Box, domains: dict, *, max_steps=MAX_STEPS,
          max_expansions=MAX_EXPANSIONS, incumbent=None) -> dict:
    """Return a shortest plan in the learned safe graph or an explicit refusal.

    Heap ties: minimum f, maximum depth, then lexicographic action sequence,
    then insertion order. A checked incumbent is an upper bound; equality
    with the frontier lower bound proves length optimality, not lexicographic
    equivalence across planners starting with different incumbents.

    A budget return may expose a verified model path as best-so-far, but cannot
    claim optimality. No_path concerns only this bounded family/known map;
    no_safe_path means that unknown/ambiguous operators may add real edges.
    """
    expanded = transitions = incumbent_transitions = 0
    lower_bound = None
    uncertain = False
    incumbent_status = "absent"

    def result(status,plan=None,states=None,*,optimal=False,from_incumbent=False,reason=None):
        return dict(status=status,plan=plan,states=states,expanded=expanded,
                    transitions=transitions,heuristic=lower_bound,optimal=optimal,
                    incumbent_status=incumbent_status,incumbent_used=from_incumbent,
                    incumbent_transitions=incumbent_transitions,
                    incomplete_domains=uncertain,reason=reason)

    if (type(start) is not Box or type(goal) is not Box or type(max_steps) is not int
            or not 0<=max_steps<=MAX_STEPS or type(max_expansions) is not int
            or not 0<=max_expansions<=MAX_EXPANSIONS):
        return result("invalid",reason="invalid_box_or_budget")
    try:
        table = _map(domains)
    except ValueError:
        return result("invalid",reason="invalid_domains")
    uncertain = any(len(rows)!=1 for rows in table.values())
    lower_bound = h(start,goal)
    best_plan = best_states = None
    if incumbent is not None:
        trial,incumbent_transitions,incumbent_status = _trace(start,incumbent,table,max_steps)
        transitions += incumbent_transitions
        if trial is not None:
            if trial[-1]==goal:
                best_plan,best_states = incumbent,trial
            else:
                incumbent_status = "wrong_goal"

    if start==goal:
        return result("plan",(),(start,),optimal=True,from_incumbent=best_plan==())
    if lower_bound>max_steps:
        return result("no_path",reason="lower_bound_exceeds_horizon")

    order = count()
    frontier = [(lower_bound,0,(),next(order),start,(start,))]
    best = {start:(0,())}
    available = tuple((name,d) for name,rows in table.items() if rows for d in _DIRECTIONS)
    while frontier:
        f,negdepth,plan,_,box,states = heappop(frontier)
        g=-negdepth
        if best.get(box)!=(g,plan):
            continue
        if best_plan is not None and f>=len(best_plan):
            return result("plan",best_plan,best_states,optimal=True,from_incumbent=True)
        if box==goal:
            return result("plan",plan,states,optimal=True)
        if g>=max_steps:
            continue
        if expanded>=max_expansions:
            return result("budget",best_plan,best_states,from_incumbent=best_plan is not None,
                          reason="expansion_budget_exhausted")
        expanded += 1
        depth = g+1
        for action in available:
            name,direction = action
            transitions += 1
            unanimous,successor = predict(table[name],box,direction)
            if not unanimous or successor is None:
                continue
            new_f = depth+h(successor,goal)
            if new_f>max_steps or (best_plan is not None and new_f>=len(best_plan)):
                continue
            new_plan = plan+(action,)
            old = best.get(successor)
            if old is not None and old<=(depth,new_plan):
                continue
            best[successor]=(depth,new_plan)
            heappush(frontier,(new_f,-depth,new_plan,next(order),successor,states+(successor,)))
    if best_plan is not None:
        return result("plan",best_plan,best_states,optimal=True,from_incumbent=True)
    return result("no_safe_path" if uncertain else "no_path",reason="exhausted_learned_horizon")
