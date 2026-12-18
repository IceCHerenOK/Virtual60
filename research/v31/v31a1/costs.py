"""V31-A.1 cohort accounting only: no oracle, launches, or I/O.

Rows identify one mode/world/ordered-session and one fresh target. Eligible
worlds come from the frozen capacity manifest, not from observed success.
Costs retain units; there is no projected marginal saving or break-even.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping

CHECKPOINTS = (1, 2, 4, 8, 16)
_OPTIONAL_COSTS = ("restore_ns", "restore_cpu_ns", "build_ns", "build_cpu_ns",
                   "solve_ns", "solve_cpu_ns", "cache_write_ns", "cache_write_cpu_ns",
                   "cache_write_bytes", "learner_search", "restore_search", "materialized_bytes",
                   "materialize_ns", "materialize_cpu_ns", "grade_checks", "grade_ns",
                   "score_evaluations", "filter_checks", "build_pairs")


def _int(value, field, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{field} must be an integer >= {minimum}")
    return value


def _label(value, field):
    if type(value) not in (int,str) or (type(value) is str and not value.strip()):
        raise ValueError(f"{field} must be a nonempty label or an integer ID")
    return value


def _hex(value, field):
    if (type(value) is not str or len(value) != 64 or
            any(c not in "0123456789abcdef" for c in value)):
        raise ValueError(f"{field} must be a lowercase SHA-256 string")
    return value


def _rows(records):
    if not all(isinstance(row, Mapping) for row in records):
        raise ValueError("records must be mappings")


def index_sessions(records):
    """Return world-row index keyed by (mode, world_id, ordinal).

    Mixed worker NDJSON is accepted; kind=batch entries are ignored here.
    Structural checks do not infer missing sessions from success or timing.
    """
    data = tuple(records)
    _rows(data)
    index = {}
    targets, used_targets = {}, {}
    for raw in data:
        if raw.get("kind") == "batch":
            continue
        if raw.get("kind", "world") != "world":
            raise ValueError("unknown session record kind")
        row = dict(raw)
        mode = _label(row.get("mode"), "mode")
        world = _label(row.get("world_id"), "world_id")
        ordinal = _int(row.get("ordinal"), "ordinal", 1)
        _int(row.get("pid"), "pid", 1)
        target = _hex(row.get("target_sha256"), "target_sha256")
        pred = row.get("prediction_sha256")
        if pred is not None:
            _hex(pred, "prediction_sha256")
        if type(row.get("solved")) is not bool or row["solved"] != (pred == target):
            raise ValueError("solved must match the independent target/prediction digests")
        _int(row.get("query_calls"), "query_calls")
        _int(row.get("snapshot_bytes"), "snapshot_bytes")
        if row.get("snapshot_sha256") is not None:
            _hex(row["snapshot_sha256"], "snapshot_sha256")
        for canonical, child in (("materialized_sha256", "materialized_snapshot_sha256"),
                                 ("materialized_bytes", "materialized_snapshot_bytes")):
            if row.get(child) is not None:
                if row.get(canonical) is not None and row[canonical] != row[child]:
                    raise ValueError(f"materialized result mismatch: {canonical}")
                row[canonical] = row[child]
        if row.get("materialized_sha256") is not None:
            _hex(row["materialized_sha256"], "materialized_sha256")
            _int(row.get("materialized_bytes"), "materialized_bytes")
        for field in _OPTIONAL_COSTS:
            if row.get(field) is not None:
                _int(row[field], field)
        key = (mode, world, ordinal)
        if key in index:
            raise ValueError("duplicate (mode, world, ordinal)")
        if (world, ordinal) in targets and targets[world, ordinal] != target:
            raise ValueError("counterfactual modes saw different targets")
        if (world, target) in used_targets and used_targets[world, target] != ordinal:
            raise ValueError("target repeated across sessions in a world")
        index[key] = row
        targets[world, ordinal] = target
        used_targets[world, target] = ordinal
    return index


def _elapsed(row, names):
    present = {_int(row[name], name) for name in names if row.get(name) is not None}
    if len(present) > 1:
        raise ValueError("conflicting elapsed-time aliases")
    return next(iter(present)) if present else None


def index_batches(batches):
    """Key mode, ordinal, pid. Parent and child wall intervals stay separate."""
    data = tuple(batches)
    _rows(data)
    result = {}
    for raw in data:
        if raw.get("kind", "batch") != "batch":
            continue
        row = dict(raw)
        key = (_label(row.get("mode"), "mode"), _int(row.get("ordinal"), "ordinal", 1),
               _int(row.get("pid"), "pid", 1))
        if key in result:
            raise ValueError("duplicate process batch")
        row["parent_elapsed_ns"] = _elapsed(row, ("parent_elapsed_ns", "launch_wall_ns"))
        row["batch_elapsed_ns"] = _elapsed(row, ("batch_elapsed_ns", "elapsed_ns"))
        row["cpu_ns"] = _elapsed(row, ("cpu_ns", "batch_cpu_ns"))
        row["artifact_write_ns"] = _elapsed(row, ("artifact_write_ns", "materialize_write_ns"))
        for field in ("world_count", "peak_rss_bytes"):
            if row.get(field) is not None:
                _int(row[field], field)
        result[key] = row
    return result


def _sum_complete(rows, field):
    return sum(row[field] for row in rows) if all(row.get(field) is not None for row in rows) else None


def _mode_report(rows, batch_index, acquisition, logged_batch_sizes):
    use_batches = Counter((row["mode"], row["ordinal"], row["pid"]) for row in rows)
    batches = [batch_index[key] for key in use_batches if key in batch_index]
    # A missing timing receipt must not read as zero startup. A subset may
    # share startup with excluded worlds, but its exact total batch wall is
    # unavailable. Keep the actual shared batch wall labeled separately.
    missing_batch_count = len(use_batches) - len(batches)
    covers_whole_batches = not missing_batch_count and all(
        selected == (batch_index[key].get("world_count") if
                     batch_index[key].get("world_count") is not None else logged_batch_sizes[key])
        for key, selected in use_batches.items())
    parent_ns = _sum_complete(batches, "parent_elapsed_ns") if not missing_batch_count else None
    child_ns = _sum_complete(batches, "batch_elapsed_ns") if not missing_batch_count else None
    residual = None if parent_ns is None or child_ns is None else parent_ns-child_ns
    if residual is not None and any(b["parent_elapsed_ns"] < b["batch_elapsed_ns"] for b in batches):
        residual = None
    write_ns = _sum_complete(batches, "artifact_write_ns") if not missing_batch_count else None
    acquisition_bytes, materialized_bytes = {}, {}
    for row in rows:
        digest = row.get("snapshot_sha256")
        if digest is not None:
            identity = (row["world_id"], digest)
            if identity in acquisition_bytes and acquisition_bytes[identity] != row["snapshot_bytes"]:
                raise ValueError("same world/snapshot hash reports different byte length")
            acquisition_bytes[identity] = row["snapshot_bytes"]
        digest = row.get("materialized_sha256")
        if digest is not None:
            identity = (row["world_id"], digest)
            if identity in materialized_bytes and materialized_bytes[identity] != row["materialized_bytes"]:
                raise ValueError("same materialized hash reports different byte length")
            materialized_bytes[identity] = row["materialized_bytes"]
    if any(acquisition_bytes[k] != materialized_bytes[k]
           for k in acquisition_bytes.keys() & materialized_bytes.keys()):
        raise ValueError("inconsistent read/written snapshot bytes")
    cache_keys = ("cache_write_ns", "cache_write_cpu_ns", "cache_write_bytes")
    calls = sum(r["query_calls"] for r in rows)
    correct = sum(r["solved"] for r in rows)
    abstained = sum(r.get("prediction_sha256") is None for r in rows)
    return {
        "targets": len(rows),
        "correct": correct, "abstained": abstained, "incorrect": len(rows)-correct-abstained,
        "correct_rate": correct/len(rows) if rows else None,
        "target_query_calls": calls,
        "common_acquisition_calls_once": acquisition,
        "acquisition_plus_target_calls": acquisition+calls,
        "calls_per_target": calls/len(rows) if rows else None,
        "actual_call_histogram": dict(sorted(Counter(r["query_calls"] for r in rows).items())),
        "restore_search": _sum_complete(rows, "restore_search"),
        "learner_search": _sum_complete(rows, "learner_search"),
        "timing_ns": {key: _sum_complete(rows, key) for key in (
            *_OPTIONAL_COSTS[:6], "materialize_ns", "materialize_cpu_ns", "grade_ns")},
        "work_detail_counts": {key: _sum_complete(rows, key) for key in (
            "score_evaluations", "filter_checks", "build_pairs", "grade_checks")},
        "snapshot_bytes_read": sum(r["snapshot_bytes"] for r in rows),
        "unique_world_snapshot_content_bytes": (sum(acquisition_bytes.values())
            if all(r.get("snapshot_sha256") is not None for r in rows) else None),
        "unique_world_snapshot_content_count": (len(acquisition_bytes)
            if all(r.get("snapshot_sha256") is not None for r in rows) else None),
        "cache_write": {**{key: _sum_complete(rows, key) for key in cache_keys},
                        "materialized_bytes_reported": sum(r.get("materialized_bytes",0) or 0 for r in rows),
                        "materialized_distinct_world_content_bytes": sum(materialized_bytes.values()),
                        "parent_artifact_write_ns_including_any_extra_worlds": write_ns,
                        "parent_artifact_write_ns_exact_cohort": write_ns if covers_whole_batches else None},
        "batches": {
            "used": len(use_batches), "missing_timing_receipts": missing_batch_count,
            "entire_batches_represent_cohort": covers_whole_batches,
            "parent_elapsed_ns_including_any_extra_worlds": parent_ns,
            "child_elapsed_ns_including_any_extra_worlds": child_ns,
            "parent_elapsed_ns_exact_cohort": parent_ns if covers_whole_batches else None,
            "startup_ipc_residual_wall_ns": residual,
            "child_cpu_ns_exact_cohort": _sum_complete(batches, "cpu_ns") if covers_whole_batches else None,
            "max_child_rss_bytes_including_any_extra_worlds": max(
                (b["peak_rss_bytes"] for b in batches if b.get("peak_rss_bytes") is not None), default=None),
        },
    }


def compare_sessions(records, batches=None, *, modes, capacities, world_ids=None,
                     checkpoints=CHECKPOINTS, acquisition_calls=None):
    """Report separate full, shrinking, and fixed-capacity cohort curves.

    Missing required rows are explicit incompleteness, not extra exclusions.
    Full-cohort checkpoints above any declared capacity get no aggregate.
    Capacity-fixed is the same world set selected at the largest checkpoint.
    Common acquisition is charged once per *counterfactual* mode and world.
    """
    records = tuple(records)
    modes = tuple(_label(m, "mode") for m in modes)
    if not modes or len(set(modes)) != len(modes):
        raise ValueError("ordered distinct modes required")
    if not isinstance(capacities, Mapping):
        raise ValueError("capacities must be a frozen world-to-count mapping")
    worlds = tuple(_label(w, "world_id") for w in (capacities if world_ids is None else world_ids))
    if not worlds or len(set(worlds)) != len(worlds) or set(capacities) != set(worlds):
        raise ValueError("distinct fixed world IDs must match capacity manifest")
    caps = {w:_int(capacities[w], "capacity") for w in worlds}
    limits = tuple(_int(k, "checkpoint", 1) for k in checkpoints)
    if not limits or tuple(sorted(set(limits))) != limits:
        raise ValueError("increasing distinct checkpoints required")
    maximum = limits[-1]
    if not isinstance(acquisition_calls, Mapping) or set(acquisition_calls) != set(worlds):
        raise ValueError("supply measured acquisition counts for each declared world")
    acquire = {w:_int(acquisition_calls[w], "acquisition calls") for w in worlds}
    index = index_sessions(records)
    batch_index = index_batches((row for row in records if row.get("kind") == "batch")
                                if batches is None else batches)
    for mode, world, ordinal in index:
        if mode not in modes or world not in caps or ordinal > min(maximum,caps[world]):
            raise ValueError("session outside frozen modes/worlds/capacity/checkpoints")
    batch_sizes = Counter((mode, ordn, row["pid"])
                          for (mode, _world, ordn), row in index.items())
    for key, n in batch_sizes.items():
        b = batch_index.get(key)
        if b is not None and b.get("world_count") is not None and b["world_count"] < n:
            raise ValueError("batch reported fewer worlds than logged rows")
    fixed = tuple(w for w in worlds if caps[w] >= maximum)

    def summarize(cohort, k):
        absent = [(m,w,o) for m in modes for w in cohort for o in range(1,k+1)
                  if (m,w,o) not in index]
        acq = sum(acquire[w] for w in cohort)
        info = {"ordinal": k, "world_ids": list(cohort), "world_count": len(cohort),
                "target_slots_per_mode": len(cohort)*k,
                "excluded_world_ids": [w for w in worlds if w not in cohort],
                "missing_sessions": [list(key) for key in absent]}
        if not cohort or absent:
            return dict(info, status="no_capacity" if not cohort else "missing_sessions", modes=None)
        return dict(info, status="matched", modes={
            m:_mode_report([index[m,w,o] for w in cohort for o in range(1,k+1)],
                           batch_index, acq, batch_sizes)
            for m in modes})

    full, shrinking, stable = [], [], []
    for k in limits:
        at_k = tuple(w for w in worlds if caps[w] >= k)
        shrinking.append(summarize(at_k,k))
        stable.append(summarize(fixed,k))
        if at_k == worlds:
            full.append(summarize(worlds,k))
        else:
            full.append({"ordinal": k, "status": "infeasible_capacity", "world_ids": list(worlds),
                         "world_count": len(worlds), "target_slots_per_mode": len(worlds)*k,
                         "excluded_world_ids": [w for w in worlds if w not in at_k], "modes": None})
    return {"checkpoints": list(limits), "world_ids": list(worlds),
            "capacities": [{"world_id":w,"targets":caps[w]} for w in worlds],
            "common_acquisition_calls_full_cohort": sum(acquire.values()),
            "startup_scope": "parent wall minus instrumented child wall; shared startup/IPC residual",
            "unique_bytes_scope": "distinct snapshot contents within each world, not filesystem allocation",
            "fixed_full_cohort": full, "shrinking_matched_cohort": shrinking,
            "fixed_capacity_cohort": stable}
