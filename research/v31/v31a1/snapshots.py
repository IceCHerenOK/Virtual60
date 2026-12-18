"""Matched V31-A.1 snapshot codecs and measured, offline restoration.

No teacher or target oracle is accepted. Program/table store the same record
identity, edges, facts and revocation evidence. Flat and History retain only
their actual acquisition receipts plus any code previously learned. Cached
signatures come from restoring those same receipts, not from program edges.
"""
from base64 import b64decode, b64encode
from hashlib import sha256
from itertools import combinations
import hmac
import json
from time import perf_counter_ns, process_time_ns

from ..v305 import ast
from ..v31a.solver import combine
from ..v31a import store

SCHEMA="virtual60.v31a1.snapshot/1"
MODES=("program","table","flat","history","flat_cache","history_cache")
MAX_SIZE=4*1024*1024


def _check(ok,text):
    if not ok:
        raise ValueError(text)


def _json(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),ensure_ascii=True,
                      allow_nan=False).encode("ascii")


def _frame(mode,rows):
    payload={"schema":SCHEMA,"mode":mode,"rows":rows}
    blob=_json({"payload":payload,"sha256":sha256(_json(payload)).hexdigest()})
    _check(len(blob)<=MAX_SIZE,"snapshot exceeds physical bound")
    return blob


def _b64(raw):
    return b64encode(raw).decode("ascii").rstrip("=")


def _raw(text):
    _check(type(text) is str and 0<len(text)<=8,"invalid executable payload")
    try:
        raw=b64decode(text+"="*((-len(text))%4),validate=True)
    except (ValueError,TypeError) as e:
        raise ValueError("invalid base64 payload") from e
    _check(_b64(raw)==text,"noncanonical base64")
    return raw


def _tree(array):
    return tuple(_tree(x) for x in array) if type(array) is list else array


def _mode(mode):
    _check(type(mode) is str and mode in MODES,"unknown snapshot mode")
    return mode


def _rows_from_program(records,mode):
    store.digest(records) # validate frozen inputs, not persisted in the new frame
    ids={row["id"]:i for i,row in enumerate(records)}
    require_receipts=mode in ("flat","history")
    rows=[]
    known={}
    for record in records:
        name,kind,edges=record["id"],record["kind"],record["deps"]
        leaf=kind=="leaf"
        if require_receipts and not leaf:
            _check(all(records[ids[d]]["kind"]=="leaf" for d in edges),
                   "raw replay represents G1 leaves and one-step G2 only")
        data=None
        if mode=="table":
            sig=(ast.signature(_tree(record["ast"])) if leaf else
                 combine(kind,*(known[d] for d in edges)))
            known[name]=sig
            data=_b64(ast.pack_base3(sig))
        elif leaf and mode in ("program","flat"):
            data=_b64(ast.pack_ast(_tree(record["ast"])))
        elif not leaf and mode=="program":
            data=0 if kind=="add" else 1
        deps=[ids[d] for d in edges] if mode in ("program","table") else []
        # Shared fixed positions. This isn't a padded representation: every
        # element encodes provenance, covered observations, or executable data.
        rows.append([name,0 if leaf else 1,record["source"],record["version"],
                     sorted(record["facts"]),record["revoked"],record.get("fault"),
                     deps,data])
    return rows


def encode(records,mode):
    """Actual compact bytes; cache modes must learn cache tables by raw replay."""
    mode=_mode(mode)
    if mode.endswith("_cache"):
        return materialize(encode(records,mode.removesuffix("_cache")))[0]
    return _frame(mode,_rows_from_program(records,mode))


def _distinct(pairs):
    out={}
    for k,v in pairs:
        _check(k not in out,"duplicate snapshot JSON key")
        out[k]=v
    return out


def _reject(_):
    raise ValueError("nonfinite JSON value")


def _label(x,maxlen):
    return type(x) is str and 1<=len(x)<=maxlen and x==x.strip() and x.isprintable()


def _fact(fact):
    return (type(fact) is list and len(fact)==2 and type(fact[0]) is int
            and 0<=fact[0]<27 and type(fact[1]) is int and 0<=fact[1]<3)


def _parse(blob,expected_mode):
    _check(type(blob) is bytes and 0<len(blob)<=MAX_SIZE,"invalid snapshot size")
    try:
        obj=json.loads(blob.decode("ascii"),object_pairs_hook=_distinct,parse_constant=_reject)
    except (UnicodeError,TypeError,RecursionError) as e:
        raise ValueError("malformed snapshot") from e
    _check(type(obj) is dict and set(obj)=={"payload","sha256"},"invalid frame")
    p=obj["payload"]
    _check(type(p) is dict and set(p)=={"schema","mode","rows"} and p["schema"]==SCHEMA,
           "unsupported snapshot schema")
    _check(type(obj["sha256"]) is str and obj["sha256"].isascii()
           and hmac.compare_digest(obj["sha256"],sha256(_json(p)).hexdigest()),"snapshot checksum mismatch")
    mode=_mode(p["mode"])
    if expected_mode is not None:
        _check(mode==_mode(expected_mode),"snapshot mode mismatch")
    rows=p["rows"]
    _check(type(rows) is list and len(rows)<=4096,"invalid record count")
    names=set()
    for pos,row in enumerate(rows):
        _check(type(row) is list and len(row)==9,"invalid record")
        name,stage,source,version,facts,revoked,fault,deps,data=row
        _check(_label(name,32) and name.isascii() and name[0].isalnum()
               and all(ch.isalnum() or ch in "_-" for ch in name) and name not in names,
               "invalid or duplicate local id")
        names.add(name)
        _check(type(stage) is int and stage in (0,1) and _label(source,128) and _label(version,128),
               "invalid provenance")
        _check(type(facts) is list and len(facts)<=27 and all(_fact(f) for f in facts)
               and facts==sorted(facts) and len({f[0] for f in facts})==len(facts),"invalid evidence")
        _check(type(revoked) is bool and (fault is None or
               (revoked and _fact(fault) and fault in facts)),"invalid revocation evidence")
        _check(type(deps) is list and len(deps)==(2 if stage and mode in ("program","table") else 0)
               and all(type(i) is int and 0<=i<pos for i in deps),"invalid prior dependency refs")
        if mode=="program" and stage:
            _check(type(data) is int and data in (0,1),"invalid composition opcode")
        elif mode in ("program","table") or (stage==0 and mode in ("flat","flat_cache")):
            _raw(data)
        elif mode.endswith("_cache"):
            if data is not None:
                _raw(data)
        else:
            _check(data is None,"raw receipt cannot contain a learned result")
    _check(_frame(mode,rows)==blob,"snapshot is not canonically encoded")
    return mode,rows


def _new_metrics(mode,blob,rows):
    return {"mode":mode,"artifact_bytes":len(blob),"payload_bytes":0,
            "g1_candidates_scanned":0,"g2_candidates_scanned":0,
            "g1_fact_checks":0,"g2_fact_checks":0,"replay_pairs_generated":0,
            "extra_score_evaluations":0,"score_evaluations":0,"source_calls":0,
            "ast_rows_evaluated":0,"composition_rows_evaluated":0,"tables_unpacked":0,
            "requested_tables":len(rows),"restored_tables":0,"ready":False,
            "unrestored_ids":[]}


def _fit(models,facts,stage,metrics):
    hits=[]
    prefix="g1" if stage==0 else "g2"
    for sig in models:
        metrics[prefix+"_candidates_scanned"]+=1
        for idx,y in facts:
            metrics[prefix+"_fact_checks"]+=1
            if sig[idx]!=y:
                break
        else:
            hits.append(sig)
    return hits[0] if len(hits)==1 else None


def _g2_catalog(known_leaves,metrics):
    learned=set(known_leaves.values())
    candidates=set()
    for lhs,rhs in combinations(sorted(known_leaves),2):
        for op in ("add","mul"):
            metrics["replay_pairs_generated"]+=1
            sig=combine(op,known_leaves[lhs],known_leaves[rhs])
            if sig not in learned:
                candidates.add(sig)
    return tuple(sorted(candidates))


def _read_known(row,mode,metrics):
    name,stage,source,version,facts,revoked,fault,deps,data=row
    use_ast=stage==0 and mode in ("program","flat","flat_cache")
    raw=_raw(data)
    metrics["payload_bytes"]+=len(raw)
    if use_ast:
        tree=ast.unpack_ast(raw)
        metrics["ast_rows_evaluated"]+=1
        return ast.signature(tree)
    metrics["tables_unpacked"]+=1
    return ast.unpack_base3(raw)


def _agree(values,facts):
    return all(values[i]==y for i,y in facts)


def _rebuild(mode,rows,blob):
    metrics=_new_metrics(mode,blob,rows)
    tables={}
    denied=set()
    leaves={}
    candidate_cache={}
    leaf_catalog=None
    live_leaf_count=0
    is_raw=mode in ("flat","history")
    for pos,row in enumerate(rows):
        name,stage,source,version,facts,revoked,fault,deps,data=row
        if stage==0:
            live_leaf_count+=1
        if revoked or any(i in denied for i in deps):
            # For byte accounting count even unusable executable payloads.
            metrics["payload_bytes"]+=len(_raw(data)) if type(data) is str else int(type(data) is int)
            denied.add(pos)
            continue
        if mode=="program" and stage:
            metrics["payload_bytes"]+=1
            sig=combine("add" if data==0 else "mul",*(tables[rows[i][0]] for i in deps))
            metrics["composition_rows_evaluated"]+=1
        elif data is not None:
            sig=_read_known(row,mode,metrics)
        elif is_raw and not stage:
            if leaf_catalog is None:
                leaf_catalog=tuple(ast.catalog())
            sig=_fit(leaf_catalog,facts,0,metrics)
        elif is_raw and len(leaves)==live_leaf_count:
            # Fitting against a spuriously smaller catalogue after one source
            # became unavailable could invent a singleton. Keep scope intact.
            key=tuple(leaves)
            if key not in candidate_cache:
                candidate_cache[key]=_g2_catalog(leaves,metrics)
            sig=_fit(candidate_cache[key],facts,1,metrics)
        else:
            sig=None
        if sig is None:
            denied.add(pos)
            continue
        _check(_agree(sig,facts),"checkpoint contradicts its measured facts")
        tables[name]=sig
        if stage==0:
            leaves[name]=sig
    metrics["replay_candidate_checks"]=metrics["g1_candidates_scanned"]+metrics["g2_candidates_scanned"]
    metrics["replay_candidates"]=metrics["replay_candidate_checks"]
    metrics["replay_facts_checked"]=metrics["g1_fact_checks"]+metrics["g2_fact_checks"]
    metrics["pair_generations"]=metrics["replay_pairs_generated"]
    metrics["restored_tables"]=len(tables)
    metrics["ready"]=len(tables)==len(rows)
    metrics["unrestored_ids"]=[rows[i][0] for i in sorted(denied)]
    return tables,metrics


def _restore(blob,expected_mode):
    start,cpu_start=perf_counter_ns(),process_time_ns()
    mode,rows=_parse(blob,expected_mode)
    parsed=perf_counter_ns()
    tables,metrics=_rebuild(mode,rows,blob)
    complete=perf_counter_ns()
    metrics.update(parse_ns=parsed-start, rebuild_ns=complete-parsed, restore_ns=complete-start,
                   restore_cpu_ns=process_time_ns()-cpu_start)
    return mode,rows,tables,metrics


def restore(blob,*,expected_mode=None):
    """Get usable signatures and actually measured offline reconstruction work."""
    _,_,tables,metrics=_restore(blob,expected_mode)
    return tables,metrics


def restore_and_materialize(blob,*,expected_mode=None):
    """Replay once; return those exact inferred tables and ordinary cache bytes.

    Callers can hold the bytes in memory and persist them after the first
    session. G1 ASTs already available in Flat stay compact. History stores
    just measured receipts plus the new exact table of each inferred function.
    """
    mode,rows,tables,metrics=_restore(blob,expected_mode)
    _check(mode in ("flat","history"),"only raw receipt modes may materialize")
    start,cpu_start=perf_counter_ns(),process_time_ns()
    for row in rows:
        name,stage=row[:2]
        if name in tables and (stage or mode=="history"):
            row[-1]=_b64(ast.pack_base3(tables[name]))
    cached=_frame(mode+"_cache",rows)
    metrics.update(cache_encode_ns=perf_counter_ns()-start,cache_encode_cpu_ns=process_time_ns()-cpu_start,
                   cache_artifact_bytes=len(cached))
    return tables,metrics,cached


def materialize(blob):
    _,metrics,cached=restore_and_materialize(blob)
    return cached,metrics
