"""Virtual60 V30: evidence-based inversion of a documented *synthetic* tuple tool.

The oracle is only ever used through its counted public callable. The planner
has a prewritten model family/identification algorithm, not prior knowledge
of this particular oracle's permutation, multipliers, or offsets.
"""
from .knowledge import ManifestError, manifest_sha256, parse_manifest
from .skills import induce, inverse, next_probe
from .runtime import BudgetExceeded
from .experience import StateError


class _NoBudget(Exception):
    pass


class _BadToolResult(Exception):
    pass


def _triple(value):
    return (type(value) in (tuple, list) and len(value) == 3 and
            all(type(v) is int and 0 <= v < 17 for v in value))


def solve(goal, tool, description, mode, state, budget):
    """Return a verified candidate, or an explicit refusal; no auto-rebind.

    tool is callable and exposes read-only name/revision/description/fingerprint
    bound by the trusted synthetic runtime. For memory modes state is an
    ExperienceStore. budget includes failed calls and final verification.
    No expected solution, hidden coefficients, or evaluator labels are read.
    """
    attempts = 0
    steps = []
    cached_rows = 0
    probes = []
    verified = False
    learned = False
    used_skill = False

    def result(status, candidate=None):
        return dict(status=status, candidate=list(candidate) if candidate is not None else None,
                    attempts=attempts, probe_calls=len([s for s in steps if s == "probe"]),
                    verify_calls=len([s for s in steps if s == "verify"]),
                    history_count=cached_rows, learned=learned, used_skill=used_skill,
                    verified=verified, steps=list(steps))

    if mode not in ("cold", "history", "skill"):
        return result("unsupported")
    if type(budget) is not int or budget < 0:
        return result("invalid_budget")
    if not _triple(goal):
        return result("invalid_goal")
    goal = tuple(goal)
    if not callable(tool):
        return result("invalid_manifest")
    try:
        # Metadata is part of the public interface; never inspect oracle internals.
        name, revision, fingerprint = tool.name, tool.revision, tool.fingerprint
        if not (isinstance(fingerprint, str) and fingerprint):
            return result("invalid_manifest")
        doc = parse_manifest(description, expected_name=name, expected_revision=revision,
                             expected_sha256=manifest_sha256(tool.description))
        key = (doc.name, doc.revision, fingerprint)
    except (AttributeError, ManifestError, TypeError, ValueError):
        return result("invalid_manifest")
    steps.append("manifest_checked")

    def query(x, stage):
        nonlocal attempts
        if attempts >= budget:
            raise _NoBudget
        attempts += 1
        steps.append(stage)
        try:
            y = tool(tuple(x))
        except BudgetExceeded:
            # Runtime rejected before admission, e.g. shared runtime fully consumed.
            attempts -= 1
            steps.pop()
            raise _NoBudget from None
        except Exception as exc:
            raise _BadToolResult from exc
        if not _triple(y):
            raise _BadToolResult
        return tuple(y)

    binding = None
    def invalidate():
        if mode != "cold" and binding is not None:
            state.rollback(*key)
            steps.append("rolled_back")

    try:
        rows, model = [], None
        if mode != "cold":
            if state is None:
                return result("invalid_state")
            binding = state.get_binding(name)
            if binding is not None and (tuple(binding) != key[1:] or state.is_tombstoned(*key)):
                steps.append("binding_rejected")
                return result("stale")
            if mode == "history":
                rows = list(state.get_history(*key))
                cached_rows = len(rows)
                if cached_rows:
                    steps.append("raw_evidence_loaded")
            elif binding is not None:
                model = state.get_skill(*key)
                if model is not None:
                    steps.append("compiled_skill_loaded")
                    used_skill = True
        if model is None:
            while True:
                answer = induce(rows)
                if answer["status"] == "identified":
                    model = answer["model"]
                    learned = True
                    steps.append("induced")
                    break
                if answer["status"] == "contradictory":
                    invalidate()
                    return result("contradiction")
                # One verification is indispensable: don't spend the last call
                # on information that cannot produce a checked answer.
                if attempts + 1 >= budget:
                    return result("budget")
                x = next_probe(rows)
                if x is None:
                    return result("unsupported")
                if not _triple(x) or any(tuple(old_x) == tuple(x) for old_x, _ in rows):
                    return result("unsupported")
                x = tuple(x)
                y = query(x, "probe")
                probes.append((x, y))
                rows.append((x, y))

        candidate = inverse(model, goal)
        if not _triple(candidate):
            invalidate()
            return result("invalid_state")
        actual = query(candidate, "verify")
        if actual != goal:
            invalidate()
            return result("verify_failed")
        verified = True
        if mode != "cold" and probes:
            # Cold acquisition's final successful action is legitimate experience.
            # Both arms receive the *same* complete acquisition transcript;
            # steady-state held-out responses (no new probes) are never appended.
            transcript = probes + [(tuple(candidate), actual)]
            state.commit_verified(*key, transcript, model=model if mode == "skill" else None)
            steps.append("committed")
        return result("ok", candidate)
    except _NoBudget:
        return result("budget")
    except StateError:
        return result("invalid_state")
    except _BadToolResult:
        return result("tool_error")
    except (TypeError, ValueError, KeyError, AttributeError):
        # A caller-supplied malformed state or a broken synthetic contract.
        return result("invalid_state")
    except RuntimeError:
        return result("tool_error")
