"""V30.3 accounting and no-P ablation for the synthetic shared-law protocol.

The cost calculation is about admitted tool attempts, not success or elapsed
time. A preview is analytical; actuals only use counts supplied by the
evaluator's ledgers. Every amortized total identifies what has already been paid.
"""
from collections.abc import Mapping
from itertools import islice
from math import log2

from ..v302.identify import PROBES, candidates_after_two

N_PERMUTATIONS = 6


def cost_comparison(n):
    """Planned acquisition costs, conditional on a true unchanged shared P."""
    if type(n) is not int or n < 1:
        raise ValueError("n must be a positive number of targets")
    return {
        "n_targets": n,
        "reset_cold": 3*n,
        "continuous_cold": 2*n+1,
        "warm_marginal": 2*n,
        "warm_anchor": 3,
        "warm_including_anchor": 2*n+3,
        "forget_p_marginal": 3*n,
    }


def _count(x):
    if type(x) is not int or x < 0:
        raise ValueError("expected nonnegative integer admitted call count")
    return x


def _counts(seq, n=None):
    if n is None:
        rows = tuple(seq)
    else:
        rows = tuple(islice(iter(seq),n+1))
        if len(rows) != n:
            raise ValueError("per-target ledgers must describe the same number of targets")
    return tuple(map(_count, rows))


def compare_actual(*, reset, continuous, warm, warm_anchor, ablated=None):
    """Summarize matched target-call ledgers without fixing deviating counts.

    Supply attempts, including failed attempts if the runtime charged them.
    Optional ablation costs are marginal; without measured ablation data the
    report leaves them unknown. A matching ledger alone does not establish that
    targets were successfully or correctly solved.
    """
    rc = _counts(reset)
    n = len(rc)
    expected = cost_comparison(n)
    cc, wp = _counts(continuous,n), _counts(warm,n)
    wa = _count(warm_anchor)
    ac = None if ablated is None else _counts(ablated,n)
    actual = {
        "reset_cold": sum(rc),
        "continuous_cold": sum(cc),
        "warm_marginal": sum(wp),
        "warm_anchor": wa,
        "warm_including_anchor": sum(wp)+wa,
        "forget_p_marginal": None if ac is None else sum(ac),
    }
    per_target = {
        "reset_cold": rc, "continuous_cold": cc,
        "warm_marginal": wp, "forget_p_marginal": ac,
    }
    matches_expected = {
        "reset_cold": rc == (3,)*n,
        "continuous_cold": cc == (3,)+(2,)*(n-1),
        "warm_marginal": wp == (2,)*n,
        "warm_anchor": wa == 3,
        "forget_p_marginal": None if ac is None else ac == (3,)*n,
    }
    return {
        "n_targets": n, "expected": expected, "actual": actual,
        "per_target": per_target, "matches_expected": matches_expected,
        "warm_saving_vs_reset_including_anchor":actual["reset_cold"]-actual["warm_including_anchor"],
        "warm_saving_vs_continuous_including_anchor":actual["continuous_cold"]-actual["warm_including_anchor"],
        "warm_saving_vs_continuous_already_paid_anchor":actual["continuous_cold"]-actual["warm_marginal"],
    }


def memory_without_p(anchor_observations):
    """Retain exactly canonical origin/ones witness pairs, with no provenance data.

    The third row is never interpreted, hashed or copied. Contract metadata,
    which must not encode P, belongs outside this projection. The result is an
    immutable tuple of integer tuples; caller mappings are not retained.
    """
    anchors = tuple(islice(iter(anchor_observations),4))
    if len(anchors) not in (2,3):
        raise ValueError("expected a two- or three-row anchor episode")
    prefix = anchors[:2]
    candidates_after_two(prefix)  # validates shape, fixed inputs, and order
    return tuple((tuple(x),tuple(y)) for x,y in prefix)


def ablation_hypotheses(anchor_without_p, target_two):
    """Witness-only models compatible with the supplied shared-P contract.

    Independent anchor/target offset and scale parameters are unconstrained
    across tasks. Thus retaining a,b of the anchor leaves all six P hypotheses
    for a compatible target. Contradictory inputs yield no model, not an
    inferred permutation.
    """
    anchor = candidates_after_two(anchor_without_p)
    target = candidates_after_two(target_two)
    allowed_perms = {model["perm"] for model in anchor}
    return tuple(model for model in target if model["perm"] in allowed_perms)


def information_accounting(artifacts=None):
    """Uniform six-way information and minimum fixed-width allocation, not JSON size."""
    if artifacts is None:
        sizes = {}
    elif isinstance(artifacts, Mapping) and all(type(k) is str and type(v) is bytes
                                                   for k,v in artifacts.items()):
        sizes = {name:len(blob) for name,blob in artifacts.items()}
    else:
        raise ValueError("artifacts must map labels to measured raw bytes")
    return {
        "remaining_permutations": N_PERMUTATIONS,
        "uniform_uncertainty_bits": log2(N_PERMUTATIONS),
        "minimum_fixed_width_bits": (N_PERMUTATIONS-1).bit_length(),
        "physical_artifact_bytes": sizes,
    }
