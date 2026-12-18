"""V30.1: load per-operator semantics, never store composition or goal data.

The only persistent format is V30's immutable ExperienceStore format. Use a
separate file per experimental arm. A bank is not a runtime and cannot detect
an unannounced semantic change; callers compare each admitted operation against
its precommitted prediction and revoke only the mismatching operator.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Final

from ..v30.experience import ExperienceStore, MAX_ROWS, StateError
from ..v30.skills import induce, validate_model

from .constraints import OPERATORS

MODES: Final = ("history", "skill")


class BankError(ValueError):
    """Stable failure code, optionally scoped to one operator."""

    def __init__(self, status, source=None):
        self.status, self.source = status, source
        super().__init__(status if source is None else f"{source}: {status}")


def _binding(source, revision, fingerprint):
    if (type(source) is not str or source not in OPERATORS or
        type(revision) is not str or not 1 <= len(revision) <= 64
        or not revision[0].isascii() or not revision[0].isalnum()
        or any(not c.isascii() or not (c.isalnum() or c in "_.-") for c in revision)
        or type(fingerprint) is not str or len(fingerprint) != 64
        or any(c not in "0123456789abcdef" for c in fingerprint)):
        raise BankError("invalid_binding")
    return source, revision, fingerprint


def _model_dict(model):
    if not isinstance(model, Mapping) or not validate_model(model):
        raise BankError("invalid_state")
    return {k:list(model[k]) for k in ("perm", "a", "b")}


def _reinduce(rows, source):
    try:
        fitted = induce(rows)
    except (ValueError,TypeError) as e:
        raise BankError("invalid_state",source) from e
    code = fitted["status"]
    if code != "identified":
        raise BankError("ambiguous" if code == "ambiguous" else "contradiction",source)
    return _model_dict(fitted["model"])


class SkillBank:
    """Raw-history and compiled instances implement the same read contract.

    Public metadata gets validated before any parameters are returned.
    No online fitting, probing, replanning, or writes happen in a read.
    """
    def __init__(self, path, mode):
        if mode not in MODES:
            raise BankError("invalid_mode")
        self.mode = mode
        try:
            self._store = ExperienceStore(path)
        except (OSError,ValueError,TypeError) as e:
            raise BankError("invalid_state") from e

    def load_many(self, bindings):
        """Return {name: model}; raise before exposing any partial models.

        V30 is frozen; its checked snapshot reader is used once for a coherent
        multi-operator preflight. Loading is not a lock around subsequent tool
        execution; V30.1 does not concurrently edit banks during an episode.
        """
        if type(bindings) not in (tuple,list) or not 1 <= len(bindings) <= len(OPERATORS):
            raise BankError("invalid_binding")
        normalized = []
        for b in bindings:
            if type(b) not in (tuple,list) or len(b) != 3:
                raise BankError("invalid_binding")
            normalized.append(_binding(*b))
        if len({b[0] for b in normalized}) != len(normalized):
            raise BankError("invalid_binding")
        try:
            entries = self._store._load()["entries"]
        except (StateError,OSError) as e:
            raise BankError("invalid_state") from e
        for source, revision, fingerprint in normalized:
            entry = entries.get(source)
            if entry is None:
                raise BankError("unknown",source)
            if ((entry["revision"],entry["fingerprint"]) != (revision,fingerprint)
                or entry["state"] != "active"):
                raise BankError("stale",source)
        models = {}
        for source, _, _ in normalized:
            entry = entries[source]
            compiled, rows = entry["skill"], entry["rows"]
            if self.mode == "skill":
                if compiled is None:
                    raise BankError("invalid_state" if rows else "unknown",source)
                models[source] = _model_dict(compiled["coefficients"])
            else:
                if compiled is not None:
                    raise BankError("invalid_state",source)
                if not rows:
                    raise BankError("unknown",source)
                models[source] = _reinduce(rows,source)
        return models

    def load(self, source, revision, fingerprint):
        return self.load_many([(source,revision,fingerprint)])[source]

    def commit(self, source, revision, fingerprint, observations, model=None):
        """Commit a complete independent acquisition. Pass probes, not traces.

        A model can be passed as a cross-check; in either arm, the same full
        learner must identify it from observations alone. Raw arm ignores the
        resulting model when persisting. Never call this with held-out answers.
        """
        key = _binding(source,revision,fingerprint)
        if (type(observations) not in (tuple,list) or not 1 <= len(observations) <= MAX_ROWS
            or any(type(row) not in (tuple,list) or len(row) != 2 for row in observations)):
            raise BankError("invalid_state",source)
        # Reuse V30's exact fitter. Existing fixture acquisitions use a complete
        # three-query observation set even if there is earlier raw evidence.
        inferred = _reinduce(observations,source)
        if model is not None and _model_dict(model) != inferred:
            raise BankError("contradiction",source)
        try:
            self._store.commit_verified(*key, observations,
                model=inferred if self.mode == "skill" else None)
        except (StateError,OSError) as e:
            raise BankError("invalid_state",source) from e

    def invalidate(self, source, revision, fingerprint):
        """Only this exact binding is tombstoned; all other model bytes survive."""
        key = _binding(source,revision,fingerprint)
        try:
            self._store.rollback(*key)
        except (StateError,OSError) as e:
            raise BankError("invalid_state",source) from e

    def rebind(self, source, revision, fingerprint):
        """Explicit evaluator-authorized empty epoch; no implicit retraining."""
        key = _binding(source,revision,fingerprint)
        try:
            self._store.rebind(*key)
        except (StateError,OSError) as e:
            raise BankError("invalid_state",source) from e
