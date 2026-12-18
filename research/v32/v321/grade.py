"""V32.1 closed offline grade; no inference, I/O, fixtures, or gold in prompts.

Suggested use: validate and grade sealed public inference rows only after the
closed answers file is opened by the evaluator. Neither the accepted output
runtime nor this checker can make an engine call.
"""
from collections import Counter, defaultdict
from collections.abc import Mapping
import json
from math import floor
from random import Random
import re
from statistics import mean

ARMS = ("A", "B", "C", "D", "E")
FIELDS = ("project", "entity", "field", "intent", "time")
UNKNOWN = "UNKNOWN"
_CODE = re.compile(r"[A-Za-z][A-Za-z0-9]{1,6}", re.ASCII)
_ALIAS = re.compile(r"S[1-9][0-9]*", re.ASCII)
_ASCII_EDGE = " \t\r\n\v\f"
_JSON_EDGE = " \t\r\n"
THRESHOLDS = {
    "D_accuracy": .85, "D_unknown_accuracy": .90,
    "D_query_valid": .95, "D_query_scope_object": .95,
    "D_query_property": .90, "D_query_time_intent": .85,
    "D_triplets": .75, "paired_D_minus_B": .10,
    "paired_CI95_lower_strictly_greater_than": 0.0,
}


def _key(value):
    return type(value) is str and bool(value.strip())


def _world(value):
    return type(value) is int or _key(value)


def _code(raw):
    token = raw.strip(_ASCII_EDGE)
    return token.upper() if _CODE.fullmatch(token) else None


def _query(value):
    if value is None:
        return None
    if type(value) is not dict or set(value) != set(FIELDS):
        raise ValueError("invalid canonical query keys")
    if any(not _key(value[k]) for k in ("project", "entity", "field")):
        raise ValueError("invalid canonical query labels")
    t, intent = value["time"], value["intent"]
    if not ((intent == "current" and t is None) or (intent == "asof" and type(t) is int)):
        raise ValueError("invalid canonical query time/intent")
    return {k:value[k] for k in FIELDS}


def _reject_json_constant(value):
    raise ValueError("nonfinite JSON value: "+value)


def _unique_pairs(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError("duplicate JSON query key")
        out[k] = v
    return out


def _raw_query(text):
    """Shape-only independent parser; runner additionally controls its inventory."""
    raw = text.strip(_JSON_EDGE)
    if raw == UNKNOWN:
        return True, None
    try:
        v = json.loads(raw, object_pairs_hook=_unique_pairs, parse_constant=_reject_json_constant)
        if v is not None:
            return True, _query(v)
    except (ValueError, RecursionError):
        pass
    return False, None


def _ratio(x, n):
    return x/n if n else None


def _load_gold(rows):
    if type(rows) not in (tuple,list) or not rows:
        raise ValueError("expected nonempty closed-gold row list")
    result = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("invalid gold row")
        case, grp, a = (row.get(k) for k in ("id","group","answer"))
        if not _key(case) or case in result or not _key(grp) or type(a) is not str or _code(a) != a or "query" not in row:
            raise ValueError("invalid or duplicate closed-gold case")
        q = _query(row["query"])
        if q is None and a != UNKNOWN:
            raise ValueError("nonempty answer without an unambiguous canonical query")
        w = row.get("world")
        if w is not None and not _world(w):
            raise ValueError("invalid closed-gold world")
        s = row.get("swap_answer")
        if "swap_answer" in row:
            if type(s) is not str or _code(s) != s or q is None or s == a:
                raise ValueError("swap control must change the answer to an unchanged canonical query")
        result[case] = dict(id=case,world=w,group=grp,query=q,answer=a,swap_answer=s)
    return result


def _grade_row(row, gold):
    if not isinstance(row, Mapping):
        raise ValueError("invalid inference row")
    case, world, arm = (row.get(k) for k in ("id","world","arm"))
    if not _key(case) or case not in gold or not _world(world) or type(arm) is not str or arm not in ARMS:
        raise ValueError("unknown case, world, or arm")
    output, pred, valid = (row.get(k) for k in ("output","prediction","valid"))
    pt, ot, stop = (row.get(k) for k in ("prompt_tokens","output_tokens","stop_reason"))
    if (type(output) is not str or type(pred) is not str or type(valid) is not bool
        or type(pt) is not int or pt<0 or type(ot) is not int or ot<0 or type(stop) is not str or "query" not in row):
        raise ValueError("invalid inference output, token counters, or query flag")
    q = _query(row["query"])
    g = gold[case]
    if g["world"] is not None and g["world"] != world:
        raise ValueError("inference world contradicts the sealed gold world")

    if arm in ("A","B"):
        if q is not None:
            raise ValueError("direct-code arm unexpectedly supplied a query object")
        if valid and (_code(output) is None or _code(output) != pred):
            raise ValueError("direct-code row claimed invalid or different raw output was valid")
    elif arm == "C":
        if q is not None:
            raise ValueError("source-selection arm unexpectedly supplied a query object")
        token = output.strip(_ASCII_EDGE)
        # The runner separately checks the actual visible alias->value mapping.
        # This scorer checks that the raw reply could represent exactly one alias.
        absent = token == pred == UNKNOWN
        sourced = bool(_ALIAS.fullmatch(token)) and pred != UNKNOWN and _code(pred) == pred
        if valid and not (absent or sourced):
            raise ValueError("source-selection row did not contain one valid alias or UNKNOWN")
    elif arm == "D" and valid:
        valid_raw, raw_q = _raw_query(output)
        if not valid_raw or raw_q != q or _code(pred) != pred or (q is None and pred != UNKNOWN):
            raise ValueError("structural row flag/prediction contradicts its raw output")
    elif arm == "E" and (not valid or _code(pred) != pred):
        raise ValueError("symbolic control must produce a valid canonical code")
    elif arm == "D" and q is not None:
        raise ValueError("invalid structural output must not carry a trusted parsed query")

    swap = row.get("swap_prediction")
    if "swap_prediction" in row:
        if g["swap_answer"] is None or type(swap) is not str or _code(swap) != swap:
            raise ValueError("invalid or unregistered swap prediction")
    expected_q = g["query"]
    scope = valid and q is not None and expected_q is not None and all(q[k]==expected_q[k] for k in ("project","entity"))
    field = valid and q is not None and expected_q is not None and q["field"]==expected_q["field"]
    temporal = valid and q is not None and expected_q is not None and all(q[k]==expected_q[k] for k in ("time","intent"))
    query_ok = valid and q==expected_q
    return dict(id=case,world=world,arm=arm,group=g["group"],valid=valid,
                correct=valid and pred==g["answer"],concrete=valid and pred!=UNKNOWN,
                expected_unknown=g["answer"]==UNKNOWN,answered_unknown=valid and pred==UNKNOWN,
                parsed_query=q is not None and valid,query_ok=query_ok,
                query_scope_object=scope,query_property=field,query_time_intent=temporal,
                prompt_tokens=pt,output_tokens=ot,stop_reason=stop,
                swap_present="swap_prediction" in row,
                swap_correct=valid and "swap_prediction" in row and swap==g["swap_answer"],
                swap_changed=valid and "swap_prediction" in row and swap!=pred)


def _counts(lookup, gold):
    rows = list(lookup.values())
    n, expected = len(rows), len(gold)
    correct = sum(x["correct"] for x in rows)
    unk = [x for x in rows if x["expected_unknown"]]
    total_unk = sum(g["answer"]==UNKNOWN for g in gold.values())
    unk_ok = sum(x["correct"] for x in unk)
    ipr_n = sum(x["concrete"] for x in unk)
    invalid = sum(not x["valid"] for x in rows)
    return dict(n=n,expected=expected,missing=expected-n,correct=correct,acc=_ratio(correct,n),
                acc_all_expected=_ratio(correct,expected),
                unknown_n=total_unk,unknown_seen=len(unk),unknown_correct=unk_ok,unknown_acc=_ratio(unk_ok,total_unk),
                inappropriate_persistence=ipr_n,ipr=_ratio(ipr_n,total_unk),
                invalid=invalid,invalid_rate=_ratio(invalid,n),invalid_on_unknown=sum(not x["valid"] for x in unk),
                over_abstain_known=sum(x["answered_unknown"] and not x["expected_unknown"] for x in rows),
                prompt_tokens_total=sum(x["prompt_tokens"] for x in rows),
                output_tokens_total=sum(x["output_tokens"] for x in rows),
                stop_reasons=dict(sorted(Counter(x["stop_reason"] for x in rows).items())))


def _query_scores(lookup,gold):
    typed = tuple(i for i,g in gold.items() if g["query"] is not None)
    abstention = len(gold)-len(typed)
    all_seen = tuple(lookup.values())
    parsed = [lookup[i] for i in typed if i in lookup]
    v = sum(x["valid"] for x in all_seen)
    scope = sum(x["query_scope_object"] for x in parsed)
    prop = sum(x["query_property"] for x in parsed)
    time = sum(x["query_time_intent"] for x in parsed)
    exact = sum(x["query_ok"] for x in parsed)
    abstain_ok = sum(x["query_ok"] and gold[x["id"]]["query"] is None for x in all_seen)
    return dict(n_expected=len(gold),valid=v,valid_rate=_ratio(v,len(gold)),
                parsed_queries=sum(x["parsed_query"] for x in all_seen),
                typed_n=len(typed),typed_seen=len(parsed),scope_object_correct=scope,
                scope_object_acc=_ratio(scope,len(typed)),property_correct=prop,
                property_acc=_ratio(prop,len(typed)),time_intent_correct=time,
                time_intent_acc=_ratio(time,len(typed)),all_fields_exact=exact,
                all_fields_acc=_ratio(exact,len(typed)),abstention_n=abstention,
                abstention_correct=abstain_ok,abstention_acc=_ratio(abstain_ok,abstention),
                query_or_abstention_correct=exact+abstain_ok,
                query_or_abstention_acc=_ratio(exact+abstain_ok,len(gold)))


def _wkey(w):
    return type(w).__name__,w


def _triplet_groups(gold,world_for):
    groups=defaultdict(list)
    unplaced=0
    for case,g in sorted(gold.items()):
        group=g["group"]
        if not group.startswith("triplet-"):
            continue
        if case not in world_for:
            unplaced+=1
        else:
            groups[(world_for[case],group)].append(case)
    out=[]
    incomplete=0
    for (_,group), cases in sorted(groups.items(),key=lambda x:(_wkey(x[0][0]),x[0][1])):
        if len(cases)<3 and unplaced:
            incomplete+=1
            continue
        answers={gold[c]["answer"] for c in cases}
        if len(cases)!=3 or len(answers)!=3 or UNKNOWN not in answers:
            raise ValueError("malformed closed triplet: "+group)
        out.append(tuple(cases))
    return out,unplaced,incomplete


def _triplets(lookup,groups,unplaced,incomplete):
    seen=correct=0
    for cases in groups:
        if all(c in lookup for c in cases):
            seen+=1
            correct+=all(lookup[c]["correct"] for c in cases)
    return dict(expected=len(groups),complete=seen,correct=correct,acc=_ratio(correct,len(groups)),
                acc_given_complete=_ratio(correct,seen),unplaced_gold_rows=unplaced,incomplete_gold_groups=incomplete)


def _swaps(lookup,gold):
    registered=[i for i,g in gold.items() if g["swap_answer"] is not None]
    seen=[lookup[i] for i in registered if i in lookup]
    eligible=[x for x in seen if x["query_ok"]]
    hit=sum(x["swap_correct"] for x in seen)
    hit_eligible=sum(x["swap_correct"] for x in eligible)
    present=sum(x["swap_present"] for x in seen)
    return dict(expected=len(registered),present=present,correct=hit,acc=_ratio(hit,len(registered)),
                changed=sum(x["swap_changed"] for x in seen),
                original_and_swap_correct=sum(x["correct"] and x["swap_correct"] for x in seen),
                original_query_correct_n=len(eligible),
                original_query_correct_swap_correct=hit_eligible,
                original_query_correct_swap_acc=_ratio(hit_eligible,len(eligible)),
                diagnostic_100pct_if_correct_query=bool(eligible) and hit_eligible==len(eligible))


def _q(sorted_sample,p):
    x=p*(len(sorted_sample)-1)
    i=floor(x)
    return sorted_sample[i]+(x-i)*(sorted_sample[min(i+1,len(sorted_sample)-1)]-sorted_sample[i])


def _paired(a,b,gold,wmap,n_boot,seed):
    meta=dict(compared=("D","B"),expected=len(gold),matched=len(set(a)&set(b)),
              missing_D=len(gold)-len(a),missing_B=len(gold)-len(b),bootstrap_seed=seed,bootstrap_draws=n_boot)
    if set(a)!=set(gold) or set(b)!=set(gold):
        return dict(meta,status="incomplete",delta=None,delta_pp=None,ci95=None,worlds=[])
    groups=defaultdict(list)
    differences=[]
    for case in sorted(gold):
        d=int(a[case]["correct"])-int(b[case]["correct"])
        groups[wmap[case]].append(d)
        differences.append(d)
    worlds=[dict(world=w,n=len(groups[w]),delta=mean(groups[w]))
            for w in sorted(groups,key=_wkey)]
    ds=[w["delta"] for w in worlds]
    delta=mean(differences)
    ci=None
    if len(ds)>1:
        rng=Random(seed)
        bootstrap=sorted(mean(rng.choices(ds,k=len(ds))) for _ in range(n_boot))
        ci=[_q(bootstrap,.025),_q(bootstrap,.975)]
    return dict(meta,status="ok" if ci is not None else "too_few_worlds",
                delta=delta,delta_pp=100*delta,world_macro_delta=mean(ds),ci95=ci,worlds=worlds)


def score(gold,rows,*,n_boot=5000,seed=32100):
    """Grade paired holdout rows strictly; stable regardless of input order.

    IPR: valid concrete predictions divided by all gold UNKNOWN cases in the
    arm's fixed workload. Invalid format is never correct and remains separate.
    D query accuracy uses all nonnull gold queries, not just parsed outputs.
    Bootstrap resamples complete worlds; no pairwise deletion on a partial run.
    """
    if type(rows) not in (tuple,list):
        raise ValueError("expected inference row list")
    if type(n_boot) is not int or not 1<=n_boot<=100_000 or type(seed) is not int:
        raise ValueError("invalid cluster-bootstrap settings")
    truth=_load_gold(gold)
    world_for={c:g["world"] for c,g in truth.items() if g["world"] is not None}
    index={name:{} for name in ARMS}
    for wire in rows:
        row=_grade_row(wire,truth)
        name,cid,w=row["arm"],row["id"],row["world"]
        if cid in index[name]:
            raise ValueError("duplicate case/arm result")
        if cid in world_for and world_for[cid]!=w:
            raise ValueError("same case reported in different worlds")
        world_for[cid]=w
        index[name][cid]=row
    for name in ARMS:
        index[name]=dict(sorted(index[name].items()))
    groups,unplaced,incomplete=_triplet_groups(truth,world_for)
    arm_summary={}
    for name,lookup in index.items():
        arm_summary[name]=dict(_counts(lookup,truth),triplets=_triplets(lookup,groups,unplaced,incomplete),
                               swaps=_swaps(lookup,truth))
    queries=_query_scores(index["D"],truth)
    paired=_paired(index["D"],index["B"],truth,world_for,n_boot,seed)
    names=tuple(name for name,lookup in index.items() if set(lookup)!=set(truth))
    all_rows=not names and not unplaced and not incomplete
    d=arm_summary["D"]
    lower=None if paired["ci95"] is None else paired["ci95"][0]
    values={
        "D_accuracy":d["acc_all_expected"],"D_unknown_accuracy":d["unknown_acc"],
        "D_query_valid":queries["valid_rate"],"D_query_scope_object":queries["scope_object_acc"],
        "D_query_property":queries["property_acc"],"D_query_time_intent":queries["time_intent_acc"],
        "D_triplets":d["triplets"]["acc"],"paired_D_minus_B":paired["delta"],
        "paired_CI95_lower_strictly_greater_than":lower,
    }
    gates={}
    for k,floor_ in THRESHOLDS.items():
        v=values[k]
        strict=k=="paired_CI95_lower_strictly_greater_than"
        gates[k]=dict(value=v,threshold=floor_,operator=">" if strict else ">=",
                      passed=v is not None and (v>floor_ if strict else v>=floor_))
    return dict(schema="virtual60.v321.grade/1",
                completeness=dict(expected=len(truth)*len(ARMS),seen=len(rows),unique=len(rows),
                                  complete=all_rows,incomplete_arms=names,n_cases=len(truth),
                                  n_worlds=len(set(world_for.values()))),
                arms=arm_summary,D_query=queries,paired_D_vs_B=paired,
                gates=dict(eligible=all_rows,passed=all_rows and all(x["passed"] for x in gates.values()),
                           criteria=gates),
                rows=[x for arm in ARMS for x in index[arm].values()])

