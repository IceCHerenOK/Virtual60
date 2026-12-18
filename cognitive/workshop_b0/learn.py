"""Workshop B.0: exact finite inference for an opaque nine-command box toy.

A world uses each (kind,axis) once, with sign/frame variants. The learner
builds no world and receives only the scalar command interface returning a Box
or a valid blocked None. Exact counts weight full feasible bijections; the
active score is greedy, not a proof of globally optimal probe schedules.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import re
from types import MappingProxyType

from .world import Box, Rule, RULES, apply_rule

BASES = tuple(dict.fromkeys((r.kind,r.axis) for r in RULES))
_RULE_ORDER = {r:i for i,r in enumerate(RULES)}
_BASE_INDEX = {p:i for i,p in enumerate(BASES)}
_RULE_BASE = {r:_BASE_INDEX[(r.kind,r.axis)] for r in RULES}
_N = len(BASES)
_FULL = (1<<_N)-1
MAX_PROBES = 27
MAX_SCENES = 64
_DIRECTIONS = (-1,1)
_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}",re.ASCII)


@dataclass(frozen=True, slots=True)
class Receipt:
    index: int
    handle: str
    box: Box
    direction: int
    result: Box | None
    reply_valid: bool
    models_before: int
    models_after: int
    rule_count_before: int
    rule_count_after: int
    split: tuple[tuple[Box | None, int], ...]


def _rules(values):
    if (type(values) not in (tuple,list) or len(values)>len(RULES)
            or any(type(r) is not Rule or r not in _RULE_ORDER for r in values)
            or len(set(values))!=len(values)):
        raise ValueError("invalid or duplicate command candidate")
    return tuple(sorted(values,key=_RULE_ORDER.__getitem__))


def _direction(direction):
    if type(direction) is not int or direction not in _DIRECTIONS:
        raise ValueError("direction must be an integer -1 or +1")


def predict(candidates,box,direction):
    """Return (unanimous, Box-or-blocked-None), never a ranked guess."""
    if type(box) is not Box:
        raise ValueError("expected Box")
    _direction(direction)
    domain = _rules(candidates)
    results = {apply_rule(box,r,direction) for r in domain}
    return (True,next(iter(results))) if len(results)==1 else (False,None)


@lru_cache(maxsize=256)
def _exact(domains):
    """Permanent and rule-completion weights using forward/back 9-bit DP."""
    mult = []
    for domain in domains:
        counts = [0]*_N
        for r in domain:
            counts[_RULE_BASE[r]] += 1
        mult.append(tuple((1<<j,n) for j,n in enumerate(counts) if n))
    def advance(dp,choices):
        out = {}
        for used,prior_count in dp.items():
            for bit,n in choices:
                if not used & bit:
                    mask = used|bit
                    out[mask] = out.get(mask,0)+prior_count*n
        return out
    left = [{0:1}]
    for choices in mult:
        left.append(advance(left[-1],choices))
    worlds = left[-1].get(_FULL,0)
    if not worlds:
        return 0, tuple(() for _ in domains), tuple((0,)*_N for _ in domains)
    right = [None]*_N + [{0:1}]
    for j in range(_N-1,-1,-1):
        right[j] = advance(right[j+1],mult[j])
    weights = []
    for j,domain in enumerate(domains):
        suffix = right[j+1]
        counts = [0]*_N
        for bit,_ in mult[j]:
            counts[bit.bit_length()-1] = sum(
                c*suffix.get(_FULL^(taken|bit),0)
                for taken,c in left[j].items() if not taken & bit
            )
        weights.append(tuple(counts))
    supported = tuple(
        tuple(r for r in domain if counts[_RULE_BASE[r]])
        for domain,counts in zip(domains,weights)
    )
    return worlds,supported,tuple(weights)


def _split(domain,weights,op,outcomes):
    groups = {}
    for r in domain:
        ans = outcomes[op][r]
        groups[ans] = groups.get(ans,0)+weights[_RULE_BASE[r]]
    return tuple(groups.items())


def _square(sizes):
    return sum(c*c for c in sizes)


def _passive(domains,weights,options,outcomes,budget,forced):
    """Build a balanced fixed schedule; no actual replies enter its design."""
    h_count = len(domains)
    plan = [] if forced is None else [forced]
    used = [set() for _ in domains]
    prefixes = [{r:() for r in domain} for domain in domains]
    def add(h,op):
        used[h].add(op)
        for r in domains[h]:
            prefixes[h][r] += (outcomes[op][r],)
    if forced is not None:
        add(*forced)
    offset = 0 if forced is None else (forced[0]+1)%h_count
    while len(plan)<budget:
        before = len(plan)
        for k in range(h_count):
            h = (k+offset)%h_count
            def score(op):
                bins = {}
                for r in domains[h]:
                    key = prefixes[h][r]+(outcomes[op][r],)
                    bins[key] = bins.get(key,0)+weights[h][_RULE_BASE[r]]
                return _square(bins.values())
            chosen = min((op for op in options if op not in used[h]),key=score,default=None)
            if chosen is not None:
                plan.append((h,chosen))
                add(h,chosen)
                if len(plan)==budget:
                    break
        if before==len(plan):
            break
    return tuple(plan)


def _active(domains,weights,options,outcomes,seen):
    best = None
    chosen = None
    for h,domain in enumerate(domains):
        if len(domain)<2:
            continue
        for op in options:
            if (h,op) in seen:
                continue
            split = _split(domain,weights[h],op,outcomes)
            if len(split)<2:
                continue
            score = _square(n for _,n in split)
            if best is None or score<best:
                best = score
                chosen = (h,op)
    return chosen


def learn(handles,query,scenes,budget=MAX_PROBES,policy="active",*,prior=None,
          forced_first=None,stop_on_identified=True):
    """Learn from actual boxed observed replies under a declared finite family.

    Scenes are unique public Box values, tried with both directions. Replayed
    prior domains (if any) must have been validated by the caller's provenance
    policy. A malformed reply (not Box or None) records the call and aborts
    without treating it as evidence. Actual callback errors are not predictions.
    """
    if (type(handles) not in (tuple,list) or len(handles)!=_N
            or any(type(h) is not str or not _LABEL.fullmatch(h) for h in handles)
            or len(set(handles))!=_N):
        raise ValueError("expected exactly nine distinct opaque handles")
    handles = tuple(sorted(handles))
    if not callable(query):
        raise ValueError("expected a counted query callable")
    if type(budget) is not int or not 0<=budget<=MAX_PROBES:
        raise ValueError("budget outside [0,27]")
    if type(policy) is not str or policy not in ("active","passive"):
        raise ValueError("unknown probe policy")
    if type(stop_on_identified) is not bool:
        raise ValueError("stop_on_identified must be boolean")
    if (type(scenes) not in (tuple,list) or not 1<=len(scenes)<=MAX_SCENES
            or any(type(b) is not Box for b in scenes) or len(set(scenes))!=len(scenes)):
        raise ValueError("expected unique public Box scenes")
    ordered = tuple(sorted(scenes,key=lambda b:(b.center,b.half,b.orientation)))
    options = tuple((b,d) for b in ordered for d in _DIRECTIONS)
    if prior is not None and (type(prior) not in (dict,MappingProxyType)
                              or any(type(h) is not str or h not in handles for h in prior)):
        raise ValueError("prior contains invalid handle")
    domains = tuple(RULES if prior is None or h not in prior else _rules(prior[h])
                    for h in handles)
    forced = None
    if forced_first is not None:
        if type(forced_first) is not tuple or len(forced_first)!=3 or budget==0:
            raise ValueError("invalid forced first query")
        h,b,d = forced_first
        _direction(d)
        if type(h) is not str or h not in handles or type(b) is not Box or b not in ordered:
            raise ValueError("forced first query outside public pool")
        forced = (handles.index(h),(b,d))
    outcomes = {op:{r:apply_rule(op[0],r,op[1]) for r in RULES} for op in options}
    worlds,domains,weights = _exact(domains)
    initial = worlds
    receipts = []
    seen = set()
    stop_reason = "budget"
    passive = (_passive(domains,weights,options,outcomes,budget,forced)
               if policy=="passive" and worlds and budget else ())
    for step in range(budget):
        if not worlds:
            stop_reason = "contradiction"
            break
        if worlds==1 and stop_on_identified:
            stop_reason = "identified"
            break
        if policy=="passive":
            chosen = passive[step] if step<len(passive) else None
        elif step==0 and forced is not None:
            chosen = forced
        elif worlds==1:
            chosen = next(((i,op) for i in range(_N) for op in options if (i,op) not in seen),None)
        else:
            chosen = _active(domains,weights,options,outcomes,seen)
        if chosen is None:
            stop_reason = "no_distinguishing_probe" if policy=="active" else "pool_exhausted"
            break
        i,op = chosen
        b,d = op
        h = handles[i]
        before,before_n = worlds,len(domains[i])
        split = _split(domains[i],weights[i],op,outcomes)
        answer = query(h,b,d)
        seen.add(chosen)
        valid = answer is None or type(answer) is Box
        if valid:
            changed = list(domains)
            changed[i] = tuple(r for r in domains[i] if outcomes[op][r]==answer)
            worlds,domains,weights = _exact(tuple(changed))
            expected = next((n for y,n in split if answer==y),0)
            if worlds!=expected:
                raise RuntimeError("inconsistent finite-class accounting")
        receipts.append(Receipt(step+1,h,b,d,answer if valid else None,valid,
                                before,worlds,before_n,len(domains[i]),split))
        if not valid:
            stop_reason = "invalid_reply"
            break
    status = ("invalid_reply" if stop_reason=="invalid_reply" else
              "contradiction" if worlds==0 else "identified" if worlds==1 else "ambiguous")
    if stop_reason=="budget" and status in ("contradiction","identified"):
        stop_reason = status
    return dict(candidates=dict(zip(handles,domains)),receipts=tuple(receipts),
                used=len(receipts),query_calls=len(receipts),policy=policy,status=status,
                stop_reason=stop_reason,initial_models=initial,remaining_models=worlds,
                prior_mode="cold" if prior is None else "provided",
                scope="declared_one_rule_per_kind_axis")
