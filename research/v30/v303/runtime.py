"""V30.3: pin the declared toy relationship separately from hidden behavior.

Keep the evaluator's make_oracle output and the wrapped V302 object evaluator-side
if a process boundary is needed. A digest pins what was declared, not whether the
declaration is true in the world. In-process object privacy is not a sandbox.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from threading import Lock

from ..v30.runtime import BudgetExceeded, CallRecord, ToolMetadata, Vec, _label
from ..v302.runtime import (
    ToolInputError, ToolExecutionError, WitnessOrderError, make_oracle,
    make_probe_session as _v302_session,
)

from ..v303.contract import OPEN, SHARED_PERMUTATION

_SHA256 = re.compile(r"[0-9a-f]{64}", re.ASCII)


@dataclass(frozen=True, slots=True)
class TransferMetadata(ToolMetadata):
    family_id: str
    relation: str
    contract_sha256: str


class TransferSession:
    """Same ordered V302 witness session with a trusted public contract pin.

    Caller (evaluator) supplies asserted family, relation and pin independently of
    presented contract text. Constructor does not derive them from the oracle.
    The D3 verifier matches a separately presented contract before D1 may infer.
    """
    __slots__ = ("__base", "__metadata", "__limit", "__lock")

    def __init__(self, oracle, *, budget, revision, trusted_contract_sha256,
                 family_id, relation):
        if type(budget) is not int or budget not in (2,3):
            raise ValueError("witness-attempt budget must be 2 or 3")
        _label(family_id, "family id")
        if type(relation) is not str or relation not in (SHARED_PERMUTATION,OPEN):
            raise ValueError("invalid declared relationship")
        if type(trusted_contract_sha256) is not str or not _SHA256.fullmatch(trusted_contract_sha256):
            raise ValueError("expected an independently trusted lowercase SHA-256 pin")
        self.__base = _v302_session(oracle,revision=revision)
        m = self.__base.metadata
        self.__metadata = TransferMetadata(
            m.name, m.revision, m.description, m.fingerprint,
            family_id, relation, trusted_contract_sha256,
        )
        self.__limit = budget
        self.__lock = Lock()

    metadata = property(lambda self: self.__metadata)
    name = property(lambda self: self.__metadata.name)
    revision = property(lambda self: self.__metadata.revision)
    description = property(lambda self: self.__metadata.description)
    fingerprint = property(lambda self: self.__metadata.fingerprint)
    used = property(lambda self: self.__base.used)
    remaining = property(lambda self: self.__limit-self.__base.used)
    limit = property(lambda self: self.__limit)
    records = property(lambda self: self.__base.records)
    probe_count = property(lambda self: self.__base.probe_count)

    def call(self, x) -> Vec:
        with self.__lock:
            if self.used >= self.__limit:
                raise BudgetExceeded("transfer witness-attempt budget exhausted")
            return self.__base(x)

    __call__ = call


def make_probe_session(oracle, *, budget=3, revision="r1",
                       trusted_contract_sha256, family_id, relation):
    return TransferSession(oracle, budget=budget, revision=revision,
                           trusted_contract_sha256=trusted_contract_sha256,
                           family_id=family_id, relation=relation)
