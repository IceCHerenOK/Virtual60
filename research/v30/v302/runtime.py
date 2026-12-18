"""V30.2: exactly three registered witness probes for one synthetic operator.

The evaluator owns the oracle and session; a child planner should see only plain
metadata and observed tuples via the narrow parent protocol. Python private
attributes alone are not a security sandbox. There is no filesystem, subprocess,
network, GPU, verification endpoint, or real tool access here.
"""
from __future__ import annotations

from hashlib import sha256
import json
from threading import Lock
from time import perf_counter_ns

from ..v30.runtime import (
    BudgetExceeded, CallRecord, ToolExecutionError, ToolInputError, ToolMetadata,
    Vec, _label, _vec,
)
from ..v302.identify import PROBES

NAME = "J"
SCHEMA = "virtual60.j-manifest.v1"
MAX_PROBES = 3


class WitnessOrderError(ToolInputError):
    """Probe is a valid tuple but is not the next canonical witness."""


class _SyntheticJ:
    """Privileged fixture callable; never pass it to the planner process."""
    __slots__ = ("__permutation", "__scales", "__offsets")

    def __init__(self, permutation, scales, offsets):
        p, a, b = map(_vec, (permutation, scales, offsets))
        if tuple(sorted(p)) != (0, 1, 2):
            raise ValueError("invalid permutation")
        if 0 in a:
            raise ValueError("scales must be nonzero residues")
        self.__permutation, self.__scales, self.__offsets = p, a, b

    def __call__(self, value) -> Vec:
        x = _vec(value)
        return tuple((a*x[i] + b) % 17 for i,a,b in
                     zip(self.__permutation,self.__scales,self.__offsets))


def make_oracle(permutation, scales, offsets):
    """Create an independent evaluator oracle; direct calls are not planner probes."""
    return _SyntheticJ(permutation, scales, offsets)


def _metadata(revision):
    _label(revision, "revision")
    doc = json.dumps(
        dict(schema=SCHEMA, name=NAME, revision=revision, n=3, modulus=17,
             form="y[i]=(a[i]*x[perm[i]]+b[i])%17", nonzero_slopes=[1,16],
             permutation="bijection:0..2", offsets=[0,16], witnesses=PROBES),
        ensure_ascii=True, sort_keys=True, separators=(",",":"),
    )
    fingerprint = sha256(doc.encode("ascii")).hexdigest()
    return ToolMetadata(NAME, revision, doc, fingerprint)


class ProbeSession:
    """Ordered witness prefix, immutable public records, at most three attempts."""
    __slots__ = ("__oracle", "__metadata", "__records", "__accepted", "__lock")

    def __init__(self, oracle, *, revision):
        if type(oracle) is not _SyntheticJ:
            raise TypeError("only the built-in synthetic J fixture is allowed")
        self.__oracle = oracle
        self.__metadata = _metadata(revision)
        self.__records = []
        self.__accepted = 0
        self.__lock = Lock()

    metadata = property(lambda self: self.__metadata)
    name = property(lambda self: self.__metadata.name)
    revision = property(lambda self: self.__metadata.revision)
    description = property(lambda self: self.__metadata.description)
    fingerprint = property(lambda self: self.__metadata.fingerprint)
    used = property(lambda self: len(self.__records))
    remaining = property(lambda self: MAX_PROBES-len(self.__records))
    limit = property(lambda self: MAX_PROBES)
    records = property(lambda self: tuple(self.__records))
    probe_count = property(lambda self: sum(r.status in ("ok","tool_failure") for r in self.__records))

    def call(self, x) -> Vec:
        with self.__lock:
            if self.used >= MAX_PROBES:
                raise BudgetExceeded("witness-attempt budget exhausted")
            start = perf_counter_ns()
            index = self.used + 1
            try:
                value = _vec(x)
            except ValueError:
                self.__records.append(
                    CallRecord(index,None,None,"invalid_input",perf_counter_ns()-start),
                )
                raise ToolInputError("expected three integer residues") from None
            if value != PROBES[self.__accepted]:
                self.__records.append(
                    CallRecord(index,value,None,"wrong_witness",perf_counter_ns()-start),
                )
                raise WitnessOrderError("expected the next canonical witness")
            try:
                response = _vec(self.__oracle(value))
            except Exception:
                self.__records.append(
                    CallRecord(index,value,None,"tool_failure",perf_counter_ns()-start),
                )
                raise ToolExecutionError("synthetic J fixture failed") from None
            self.__accepted += 1
            self.__records.append(CallRecord(index,value,response,"ok",perf_counter_ns()-start))
            return response

    __call__ = call


def make_probe_session(oracle, *, revision="r1"):
    return ProbeSession(oracle, revision=revision)
