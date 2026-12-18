"""Evaluator-only exact search in the immutable B.0 box algebra.

No learned planner, source operator implementation, or live tool is imported.
Reference geometry is computed by the original independent B.0 verifier.
"""
from collections.abc import Mapping
from functools import lru_cache

from ..workshop_b0.verify import reference
from ..workshop_b0.world import Box, Rule, HANDLES


@lru_cache(maxsize=49_152)
def _geometry(box, rule, direction):
    # The cache key is the full immutable pose and semantic rule, not the
    # opaque label or world ID. A changed binding cannot reuse a wrong edge.
    return reference(box, rule, direction)


def _mapping(truth):
    if not isinstance(truth, Mapping):
        raise ValueError("expected an evaluator mapping of opaque labels to rules")
    data = dict(truth)
    if not data or any(type(h) is not str or h not in HANDLES or type(r) is not Rule
                       for h, r in data.items()):
        raise ValueError("invalid evaluator mapping")
    return data


def _check(start, goal, max_steps):
    if type(start) is not Box or type(goal) is not Box:
        raise ValueError("expected valid Box states")
    if type(max_steps) is not int or not 0 <= max_steps <= 6:
        raise ValueError("max_steps must be an integer in [0,6]")


def optimum(start, goal, truth, max_steps=6):
    """Return bounded exact shortest distance and every optimal first label.

    The first possible meeting follows a complete pair of BFS balls at radii
    l,r with l+r incremented by exactly one each round. A shortest path of
    length l+r must have a meeting at depths exactly l and r; a shallower
    meeting would already have occurred. For each newly reached forward
    state we propagate the union of first labels of *all* shortest paths.
    This also handles two different labels leading to an identical pose.
    """
    _check(start, goal, max_steps)
    data = _mapping(truth)
    actions = tuple((h, d) for h in sorted(data) for d in (-1, 1))
    edges = tuple((data[h], d) for h, d in actions)

    expanded = [0, 0]
    requests = 0

    def result(distance, mask=0, meets=0):
        return {
            "distance": distance,
            "first": tuple(a for i, a in enumerate(actions) if mask & (1 << i)),
            "meet_count": meets,
            "forward_expanded": expanded[0],
            "backward_expanded": expanded[1],
            "reference_requests": requests,
        }

    if start == goal:
        return result(0, meets=1)

    frontier = {start: 0}
    reverse = {goal}
    seen_from_start = {start}
    seen_from_goal = {goal}
    for depth in range(1, max_steps + 1):
        if depth % 2:
            fresh = {}
            for box, mask in frontier.items():
                expanded[0] += 1
                for i, (rule, direction) in enumerate(edges):
                    reached = _geometry(box, rule, direction)
                    requests += 1
                    if reached is not None and reached not in seen_from_start:
                        fresh[reached] = fresh.get(reached, 0) | (mask or (1 << i))
            frontier = fresh
            seen_from_start.update(frontier)
        else:
            fresh = set()
            for box in reverse:
                expanded[1] += 1
                for rule, direction in edges:
                    predecessor = _geometry(box, rule, -direction)
                    requests += 1
                    if predecessor is None or predecessor in seen_from_goal:
                        continue
                    # A forward edge, not inverse assertion, is the evidence
                    # used to admit this predecessor into the reverse ball.
                    requests += 1
                    if _geometry(predecessor, rule, direction) == box:
                        fresh.add(predecessor)
            reverse = fresh
            seen_from_goal.update(reverse)

        meeting = reverse.intersection(frontier)
        if meeting:
            all_first = 0
            for box in meeting:
                all_first |= frontier[box]
            return result(depth, all_first, len(meeting))
        if not frontier or not reverse:
            # One complete reachable component was exhausted without ever
            # intersecting the other ball (which contains its own endpoint).
            break
    return result(None)


def validate_path(start, goal, truth, plan, max_steps=6):
    """Replay a proposal independently and compare full final Box equality.

    Refuses wrong label, invalid direction, blocked edge or non-goal end.
    'failed_step' is 1-based when an action is invalid or blocked; otherwise
    None. 'states' includes the starting pose and every accepted step.
    This is pure replay, not an external invocation or an optimality claim.
    """
    _check(start, goal, max_steps)
    data = _mapping(truth)
    states = [start]

    def result(status, failed_step=None):
        return {
            "status": status, "valid": status == "ok",
            "states": tuple(states), "failed_step": failed_step, "final": states[-1],
        }

    if type(plan) not in (tuple, list):
        return result("invalid_plan")
    if len(plan) > max_steps:
        return result("over_budget")
    for step, action in enumerate(plan, 1):
        if type(action) not in (tuple, list) or len(action) != 2:
            return result("invalid_action", step)
        handle, direction = action
        if type(handle) is not str or handle not in data or type(direction) is not int or direction not in (-1, 1):
            return result("invalid_action", step)
        reached = _geometry(states[-1], data[handle], direction)
        if reached is None:
            return result("blocked", step)
        states.append(reached)
    return result("ok" if states[-1] == goal else "wrong_goal")

