"""V31-A precommitted complete-success cost gate on independent worlds.

Units are evaluator-defined search work, not time, hardware, or bytes. The
preregistered G3 denominator is four targets per world. Diagnostic raw costs
never turn cheaper failures into improvement.
"""
from __future__ import annotations

from collections.abc import Mapping
from fractions import Fraction
from math import ceil, floor, fsum, isfinite
from random import Random

G3_TARGETS = 4
MIN_REDUCTION = 0.25
MIN_INDEPENDENT_WORLDS = 2


def _integer(value, field, *, minimum=None):
    if type(value) is not int or (minimum is not None and value < minimum):
        raise ValueError(f"{field} must be an integer" +
                         (f" >= {minimum}" if minimum is not None else ""))
    return value


def paired_bootstrap(deltas, seed=3105, reps=5000) -> list[float]:
    """Two-sided 95% percentile interval for mean paired program-flat work.

    Each entry is one independent world's aggregate, not a held-out point
    or a target within a world. Resample those paired differences intact.
    Empty or nonfinite inputs have no meaningful interval and raise; a single
    finite entry returns a degenerate *descriptive* interval.
    """
    _integer(seed, "seed")
    _integer(reps, "reps", minimum=1)
    values = tuple(deltas)
    if not values:
        raise ValueError("at least one world delta is needed")
    if any(type(x) not in (int,float) or not isfinite(x) for x in values):
        raise ValueError("world deltas must be finite numbers")
    if len(set(values)) == 1:
        return [float(values[0]), float(values[0])]
    divide = len(values)
    scaled = tuple(float(x)/divide for x in values)
    rng = Random(seed)
    means = sorted(fsum(scaled[rng.randrange(divide)] for _ in values) for _ in range(reps))

    def percentile(q):
        pos = q*(len(means)-1)
        low = floor(pos)
        frac = pos-low
        if frac == 0:
            return float(means[low])
        return float((1-frac)*means[low]+frac*means[low+1])

    return [percentile(0.025), percentile(0.975)]


def break_even(acquisition_extra, saving_per_target) -> int | None:
    """Smallest n>=0 where extra upfront work <= n * net work saved per target.

    Nonpositive upfront extra is already paid back at n=0, even when later
    targets lose work; this does not assert ongoing benefit. A positive debt
    with zero or negative saving can never be recovered.
    """
    def rational(value, field):
        if type(value) is int or type(value) is Fraction:
            return Fraction(value)
        if type(value) is float and isfinite(value):
            return Fraction(str(value))
        raise ValueError(f"{field} must be a finite number")

    extra = rational(acquisition_extra, "acquisition_extra")
    saving = rational(saving_per_target, "saving_per_target")
    if extra <= 0:
        return 0
    return ceil(extra/saving) if saving > 0 else None


def _row(row):
    if not isinstance(row, Mapping):
        raise ValueError("each row must be one independent world's mapping")
    try:
        values = {k: _integer(row[k], k, minimum=0)
                  for k in ("program_ok","flat_ok","program_search","flat_search")}
    except KeyError as exc:
        raise ValueError(f"missing world metric: {exc.args[0]}") from exc
    n = _integer(row.get("targets", G3_TARGETS), "targets", minimum=1)
    if max(values["program_ok"],values["flat_ok"]) > n:
        raise ValueError("successful targets cannot exceed the world denominator")
    return {"targets":n, **values}


def scientific_gate(rows):
    """Report scope and a conservative threshold decision, never pool failures.

    PASS requires identical *full* target coverage in every world, at least
    two independent worlds, >=25% aggregate search-work reduction relative
    to Flat, paired 95% CI upper <0, and a strict majority of worlds faster.
    Equal incomplete counts do not guarantee the same target IDs, and even
    matched partial failures cannot be counted as cheaper work. In incomplete
    samples only raw work and descriptive direction are returned; no cost CI
    or admissible reduction is computed.
    """
    worlds = tuple(_row(row) for row in rows)
    n = len(worlds)
    targets = sum(row["targets"] for row in worlds)
    p_ok = sum(row["program_ok"] for row in worlds)
    f_ok = sum(row["flat_ok"] for row in worlds)
    covers = tuple(row["program_ok"] == row["flat_ok"] == row["targets"] for row in worlds)
    noninferior = bool(n) and all(row["program_ok"] >= row["flat_ok"] for row in worlds)
    full = bool(n) and all(covers)

    p_work = sum(row["program_search"] for row in worlds)
    f_work = sum(row["flat_search"] for row in worlds)
    deltas = tuple(row["program_search"]-row["flat_search"] for row in worlds)
    faster = sum(delta < 0 for delta in deltas)
    tied = sum(delta == 0 for delta in deltas)
    slower = n-faster-tied
    majority = 2*faster > n
    eligible = full and n >= MIN_INDEPENDENT_WORLDS and f_work > 0
    ci = paired_bootstrap(deltas) if eligible else None
    reduction = (f_work-p_work)/f_work if eligible else None
    reduction_pass = eligible and 4*(f_work-p_work) >= f_work
    ci_pass = ci is not None and ci[1] < 0
    if not n:
        verdict = "no_worlds"
    elif not full:
        verdict = "inferior_coverage" if not noninferior else "incomplete_coverage"
    elif n < MIN_INDEPENDENT_WORLDS:
        verdict = "insufficient_worlds"
    elif f_work == 0:
        verdict = "zero_baseline_work"
    elif not reduction_pass:
        verdict = "reduction_below_threshold"
    elif not ci_pass:
        verdict = "paired_ci_not_negative"
    elif not majority:
        verdict = "not_majority_of_worlds"
    else:
        verdict = "pass"
    return {
        "verdict": verdict, "passed": verdict == "pass", "worlds": n,
        "coverage": {"targets": targets, "program_ok": p_ok, "flat_ok": f_ok,
                     "program_rate": p_ok/targets if targets else None,
                     "flat_rate": f_ok/targets if targets else None,
                     "full_worlds": sum(covers), "full_equal": full,
                     "program_noninferior_each_world": noninferior},
        "cost": {"program_search": p_work, "flat_search": f_work,
                 "paired_delta_mean": (p_work-f_work)/n if n else None,
                 "raw_relative_reduction": (f_work-p_work)/f_work if f_work else None,
                 "eligible_for_comparison": eligible,
                 "relative_reduction": reduction, "reduction_at_least_25pct": reduction_pass},
        "direction": {"faster": faster, "tied": tied, "slower": slower,
                      "strict_majority_faster": majority},
        "paired_ci95": ci, "paired_ci_upper_negative": ci_pass,
        "per_world": [dict(row, delta=delta) for row,delta in zip(worlds,deltas)],
    }
