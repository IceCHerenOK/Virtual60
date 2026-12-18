"""V30.3 conditional transfer for one declared synthetic law only.

An independently pinned current contract can assert shared permutation. The
permutation itself must come from verified anchor evidence, not from metadata,
target labels, or a guessed prior. Two target witnesses then support only a
conditionally correct map. Optional third-witness audit is in the same live
session and can independently identify the target even when the law is false.
"""
from dataclasses import dataclass, field
import re

from ..v30.runtime import BudgetExceeded
from ..v302.identify import PROBES, candidates_after_two, certify, predict

from .contract import Contract, ContractError, SHARED_PERMUTATION, parse_contract, validate_contract
from .law_store import Anchor, LawStore, LawError

CONDITIONAL = "conditional_on_shared_contract"
_SHA256 = re.compile(r"[a-f0-9]{64}", re.ASCII)


@dataclass(slots=True)
class _Continuation:
    session: object
    anchor: Anchor
    store: LawStore
    expected_third: tuple
    revoked: bool = False


@dataclass(frozen=True, slots=True)
class TransferResult:
    status: str
    attempts: int
    total_attempts: int
    observations: tuple = ()
    used_anchor: bool = False
    anchor_status: str | None = None
    revocation_persisted: bool = False
    _audit_revoked: bool = field(default=False, repr=False)
    _model_data: tuple | None = field(default=None, repr=False)
    _continuation: _Continuation | None = field(default=None, repr=False, compare=False)

    @property
    def conditional_revoked(self):
        return self._audit_revoked or (
            self._continuation is not None and self._continuation.revoked)

    @property
    def model(self):
        if self._model_data is None or (self.status == CONDITIONAL and self.conditional_revoked):
            return None
        return dict(zip(("perm", "a", "b"), self._model_data))

    @property
    def verified(self):
        return self.status in ("identified","revoked") and self.model is not None

    def public(self):
        """Serializable evidence snapshot, without the live session capability."""
        return dict(status=self.status, attempts=self.attempts, total_attempts=self.total_attempts,
                    observations=self.observations, model=self.model, verified=self.verified,
                    used_anchor=self.used_anchor, anchor_status=self.anchor_status,
                    conditional_revoked=self.conditional_revoked,
                    revocation_persisted=self.revocation_persisted)


def _model_data(model):
    return tuple(tuple(model[k]) for k in ("perm", "a", "b")) if model is not None else None


def _counter(session):
    n = session.used
    if type(n) is not int or not 0 <= n <= len(PROBES):
        raise ValueError("invalid admitted-call ledger")
    return n


def _checked_contract(raw, session):
    meta = session.metadata
    pins = dict(expected_name=meta.name, expected_revision=meta.revision,
                expected_sha256=meta.contract_sha256)
    declared = (validate_contract(raw, **pins) if type(raw) is Contract else
                parse_contract(raw, **pins))
    if (declared.family_id, declared.relation) != (meta.family_id, meta.relation):
        raise ContractError("contract does not match trusted metadata")
    return declared


def _decide_anchor(anchor, store, declared, strict):
    if strict:
        return "strict"
    if declared.relation != SHARED_PERMUTATION:
        return "open_contract"
    if anchor is None:
        return "absent"
    if type(anchor) is not Anchor:
        return "invalid_anchor"
    if (anchor.family_id,anchor.revision) != (declared.family_id,declared.revision):
        return "foreign_binding"
    if anchor.status != "confirmed":
        return anchor.status
    p = anchor.permutation
    if (type(p) is not tuple or len(p) != 3 or any(type(x) is not int for x in p)
            or set(p) != {0, 1, 2}
            or type(anchor.fingerprint) is not str or _SHA256.fullmatch(anchor.fingerprint) is None
            or type(anchor.proof_sha256) is not str or _SHA256.fullmatch(anchor.proof_sha256) is None):
        return "invalid_anchor"
    if type(store) is not LawStore:
        return "missing_anchor_store"
    if not store.is_current(anchor):
        return "outdated_anchor"
    return "used"


def _sample(session, x):
    try:
        if session.remaining <= 0:
            return ("budget",None)
        before = _counter(session)
        y = session(x)
        if _counter(session) != before+1:
            return ("tool_error",None)
    except BudgetExceeded:
        return ("budget",None)
    except Exception:
        return ("tool_error",None)
    if (type(y) not in (tuple,list) or len(y) != 3
            or any(type(k) is not int or not 0 <= k < 17 for k in y)):
        return ("tool_error",None)
    return (None,(x,tuple(y)))


def transfer(session, contract, anchor=None, *, budget=3, strict=False, store=None):
    """Acquire one fresh J within the declared applicability of the toy model.

    The caller provides a LawStore-loaded anchor snapshot and the source store,
    or falls back to three probes. A detached snapshot cannot demonstrate that
    its persisted proof has not since been revoked. A false/foreign/open law never becomes exact by
    previous-task authority; only this J's third answer gives exact evidence.
    An invalid target contract is not recast as open access.
    """
    if type(budget) is not int or not 0 <= budget <= len(PROBES) or type(strict) is not bool:
        return TransferResult("invalid_budget",0,0)
    try:
        if not callable(session) or _counter(session) != 0:
            return TransferResult("invalid_session",0,0)
    except (AttributeError,TypeError,ValueError):
        return TransferResult("invalid_session",0,0)
    try:
        declared = _checked_contract(contract,session)
    except (ContractError,AttributeError,TypeError):
        return TransferResult("invalid_contract",0,0)
    arm = _decide_anchor(anchor,store,declared,strict)
    use_p = arm == "used"
    rows = []
    limit = 2 if use_p else 3

    def result(status, model=None, continuation=None):
        n = _counter(session)
        return TransferResult(status,n,n,tuple(rows),use_p,arm,
                              _model_data=_model_data(model),_continuation=continuation)

    for x in PROBES[:limit]:
        if _counter(session) >= budget:
            return result("budget")
        error,row = _sample(session,x)
        if error is not None:
            return result(error)
        rows.append(row)
        if len(rows) == 2 and not candidates_after_two(rows):
            return result("contradiction")
    if use_p:
        matched, = (m for m in candidates_after_two(rows) if m["perm"] == anchor.permutation)
        continuation = _Continuation(session,anchor,store,predict(matched,PROBES[2]))
        return result(CONDITIONAL,matched,continuation)
    exact = certify(rows)
    return result(exact.status,exact.model)


def audit(conditional, session, *, store=None):
    """Spend one optional third probe on the very session that gathered the prefix.

    If the bound assumption fails, revoke this conditional proof in memory and
    attempt a proof-specific tombstone in the original anchor store. A valid
    third answer may still independently identify a different map. No silent
    retry, rollback of true observations or substitution of a fresh session.
    """
    if type(conditional) is not TransferResult or conditional.status != CONDITIONAL:
        return TransferResult("invalid_audit",0,0)
    continuation = conditional._continuation
    if (continuation is None or continuation.session is not session or continuation.revoked
            or conditional.total_attempts != 2 or len(conditional.observations) != 2):
        return TransferResult("invalid_audit",0,0)
    origin = continuation.store
    if store is not None and (type(store) is not LawStore or store.path != origin.path
                              or store.mode != origin.mode):
        return TransferResult("invalid_audit",0,0)
    try:
        if _counter(session) != 2:
            return TransferResult("invalid_audit",0,0)
    except (ValueError,TypeError,AttributeError):
        return TransferResult("invalid_audit",0,0)
    error,row = _sample(session,PROBES[2])
    total = _counter(session)
    if error is not None:
        return TransferResult(error,total-2,total,conditional.observations,True,
                              conditional.anchor_status)
    observations = conditional.observations + (row,)
    actual = certify(observations)
    revoked = row[1] != continuation.expected_third
    saved = False
    if revoked:
        continuation.revoked = True
        anchor = continuation.anchor
        try:
            state = origin.revoke(anchor.family_id,anchor.revision,anchor.fingerprint,
                                  expected_proof=anchor.proof_sha256)
            saved = state.status == "revoked"
        except LawError:
            # The local conditional proof is still unusable; do not claim
            # that another store generation was tombstoned successfully.
            pass
    status = "revoked" if revoked and actual.status == "identified" else actual.status
    return TransferResult(status,total-2,total,observations,True,conditional.anchor_status,saved,
                          _audit_revoked=revoked,_model_data=_model_data(actual.model))
