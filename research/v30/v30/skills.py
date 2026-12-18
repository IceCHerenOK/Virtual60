"""V30 bounded induction. Synthetic 3-coordinate grammar, not arbitrary tools.

Given the grammar (not its instance), enumerate compatible models in factored
form. All model fitting uses only observed inputs/outputs. Source identity,
revision and documentation binding are enforced by the caller's store.
"""
from hashlib import sha256
from itertools import permutations
import json
from math import prod
from collections.abc import Mapping

P, N = 17, 3
PERMS = tuple(permutations(range(N)))
SCALES = (1, 2, 3, 4)
PROBES = ((0, 0, 0), (1, 1, 1), (1, 2, 3))


def _triple(value, lo=0, hi=16):
    if not isinstance(value, (tuple, list)) or len(value) != N or any(
        type(z) is not int or not lo <= z <= hi for z in value
    ):
        raise ValueError(f"expected three integers in [{lo},{hi}]")
    return tuple(value)


def validate_model(model):
    """Return bool; reject extra keys, out-of-range values and non-permutations."""
    if not isinstance(model, Mapping) or set(model) != {"perm", "a", "b"}:
        return False
    try:
        perm = _triple(model["perm"], 0, 2)
        _triple(model["a"], 1, 4)
        _triple(model["b"])
    except ValueError:
        return False
    return len(set(perm)) == N


def _obs(rows):
    for row in rows:
        if isinstance(row, Mapping) and "x" in row and "y" in row:
            x, y = row["x"], row["y"]
        elif isinstance(row, (tuple, list)) and len(row) == 2:
            x, y = row
        else:
            raise ValueError("observation must include x,y")
        yield _triple(x), _triple(y)


def _fit(rows):
    # For one output coordinate and one hypothesized input coordinate, a single
    # observation fixes b once a is chosen. All remaining observations filter a.
    choices = {}
    for j in range(N):
        for k in range(N):
            if rows:
                x0, y0 = rows[0]
                pairs = ((a, (y0[j] - a * x0[k]) % P) for a in SCALES)
                ok = tuple((a, b) for a, b in pairs if all(
                    (a*x[k] + b) % P == y[j] for x, y in rows[1:]
                ))
            else:
                ok = tuple((a,b) for a in SCALES for b in range(P))
            choices[j, k] = ok
    feasible = []
    count = 0
    for perm in PERMS:
        m = prod(len(choices[j,k]) for j,k in enumerate(perm))
        if m:
            feasible.append(perm)
            count += m
    return choices, feasible, count


def _normalized(observations):
    raw = list(_obs(observations))
    return raw, sorted(set(raw))


def induce(observations):
    """Precisely count compatible grammar instances; abstain unless unique."""
    raw, rows = _normalized(observations)
    choices, feasible, count = _fit(rows)
    model = None
    if count == 1:
        perm, = feasible
        selected = [choices[j,k][0] for j,k in enumerate(perm)]
        model = {"perm":list(perm), "a":[a for a,_ in selected], "b":[b for _,b in selected]}
    digest = sha256(json.dumps(rows, separators=(",",":")).encode("ascii")).hexdigest()
    return {"status": ("contradictory" if count == 0 else "identified" if count == 1 else "ambiguous"),
            "candidate_count":count, "model":model,
            "evidence":{"rows":len(raw), "unique_pairs":len(rows),
                        "viable_permutations":len(feasible), "observations_sha256":digest}}


def next_probe(observations):
    """Return a probe only when viable grammar models disagree on its output.

    The origin gives offsets; unit vector (1,1,1) distinguishes all scales;
    (1,2,3) then distinguishes the three source coordinates. Thus even from
    arbitrary compatible histories, these three queries suffice, and only
    those that actually partition the current candidate set are requested.
    """
    _, rows = _normalized(observations)
    choices, feasible, count = _fit(rows)
    if count <= 1:
        return None
    for x in PROBES:
        for j in range(N):
            outputs = {(a * x[perm[j]] + b) % P for perm in feasible for a,b in choices[j,perm[j]]}
            if len(outputs) > 1:
                return x
    raise AssertionError("identifying probe basis failed on non-singleton family")


def predict(model, x):
    if not validate_model(model):
        raise ValueError("invalid bounded model")
    x = _triple(x)
    return tuple((a*x[k]+b) % P for k,a,b in zip(model["perm"],model["a"],model["b"]))


def inverse(model, goal):
    if not validate_model(model):
        raise ValueError("invalid bounded model")
    goal = _triple(goal)
    x = [0]*N
    for y,k,a,b in zip(goal, model["perm"], model["a"], model["b"]):
        x[k] = (pow(a,-1,P)*(y-b)) % P
    return tuple(x)


def learn(query, observations=(), max_calls=3):
    """Count complete synthetic input/output calls; same path for raw history and cold."""
    if type(max_calls) is not int or max_calls < 0:
        raise ValueError("max_calls must be nonnegative")
    history = list(_obs(observations))
    calls = 0
    while calls < max_calls:
        x = next_probe(history)
        if x is None:
            break
        y = _triple(query(x))
        calls += 1
        history.append((x,y))
    result = induce(history)
    result.update(calls=calls, observations=history)
    return result
