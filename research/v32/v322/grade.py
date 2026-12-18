"""V32.2 blind, offline grading of sealed field/answer rows.

No I/O, fixture creation, model dependencies, prompt construction, or answer
repair. The strongest simple comparator is a caller-pinned dev choice; this
module never chooses a comparator by looking at holdout results.
"""
from collections import Counter, defaultdict
from collections.abc import Mapping
from math import floor
from random import Random
import re

BASE_ARMS = ("A", "B", "C", "D", "E")
ARMS = BASE_ARMS + tuple(a+"_guard" for a in BASE_ARMS)
QUERY_KEYS = ("project", "entity", "field", "intent", "time")
UNKNOWN = "UNKNOWN"
_CODE = re.compile(r"[A-Z][A-Z0-9]{1,6}", re.ASCII)
THRESHOLDS = dict(field_accuracy=.90, final_accuracy=.85, unknown_accuracy=.90,
                  triplet_accuracy=.75, delta_vs_A=.10, ci95_lower_vs_A=0.0)


def _label(x):
    return type(x) is str and bool(x.strip())


def _world(x):
    return type(x) is int or _label(x)


def _wkey(w):
    return type(w).__name__,w


def _code(x):
    return type(x) is str and _CODE.fullmatch(x) is not None


def _query(q):
    if q is None:
        return None
    if type(q) is not dict or set(q) != set(QUERY_KEYS):
        raise ValueError("invalid canonical query keys")
    if any(not _label(q[k]) for k in ("project","entity","field")):
        raise ValueError("invalid canonical query labels")
    if not ((q["intent"] == "current" and q["time"] is None) or
            (q["intent"] == "asof" and type(q["time"]) is int)):
        raise ValueError("invalid canonical query intent/time")
    return {k:q[k] for k in QUERY_KEYS}


def _load_gold(rows):
    if type(rows) not in (list,tuple) or not rows:
        raise ValueError("expected nonempty closed-gold row list")
    result={}
    for row in rows:
        if not isinstance(row,Mapping):
            raise ValueError("bad gold row")
        case,group,world,answer=(row.get(k) for k in ("id","group","world","answer"))
        if (not _label(case) or case in result or not _label(group) or not _world(world)
            or not _code(answer) or "query" not in row):
            raise ValueError("bad or duplicate closed-gold case")
        q=_query(row["query"])
        if q is None and answer!=UNKNOWN:
            raise ValueError("concrete gold needs an unambiguous canonical query")
        result[case]=dict(world=world,group=group,answer=answer,query=q)
    return dict(sorted(result.items()))


def _grade_row(row,gold):
    if not isinstance(row,Mapping):
        raise ValueError("bad inference row")
    case,world,arm=(row.get(k) for k in ("id","world","arm"))
    if not _label(case) or case not in gold or not _world(world) or type(arm) is not str or arm not in ARMS:
        raise ValueError("unknown case, world, or arm")
    g=gold[case]
    if g["world"]!=world:
        raise ValueError("inference world contradicts the sealed gold world")
    if "field" not in row or "query" not in row:
        raise ValueError("missing field/query ledger column")
    pred,field,q,valid=(row.get(k) for k in ("prediction","field","query","valid"))
    pt,ot,stop=(row.get(k) for k in ("prompt_tokens","output_tokens","stop_reason"))
    if (type(pred) is not str or (field is not None and not _label(field)) or type(valid) is not bool
        or type(pt) is not int or pt<0 or type(ot) is not int or ot<0 or type(stop) is not str):
        raise ValueError("invalid prediction, field, output validity, or token counters")
    if valid and not _code(pred):
        raise ValueError("row claims noncanonical answer code is valid")
    q=_query(q)
    if q is not None and field!=q["field"]:
        raise ValueError("field column contradicts parsed query field")
    expected_q=g["query"]
    exact=valid and pred==g["answer"]
    concrete=valid and pred!=UNKNOWN
    field_ok=bool(valid and expected_q is not None and field==expected_q["field"])
    return dict(id=case,world=world,arm=arm,group=g["group"],valid=valid,correct=exact,
                concrete=concrete,answered_unknown=valid and pred==UNKNOWN,
                expected_unknown=g["answer"]==UNKNOWN,field_present=valid and field is not None,
                field_correct=field_ok,query_correct=valid and q==expected_q,
                prompt_tokens=pt,output_tokens=ot,stop_reason=stop)


def _rate(n,d):
    return n/d if d else None


def _counts(lookup,cases,gold):
    rs=[lookup[i] for i in cases if i in lookup]
    n,expected=len(rs),len(cases)
    correct=sum(r["correct"] for r in rs)
    invalid=sum(not r["valid"] for r in rs)
    unknown=[r for r in rs if r["expected_unknown"]]
    unknown_n=sum(gold[i]["answer"]==UNKNOWN for i in cases)
    unknown_ok=sum(r["correct"] for r in unknown)
    false_unknown=sum(r["concrete"] for r in unknown)
    wrong_concrete=sum(r["concrete"] and not r["correct"] for r in rs)
    fields=sum(gold[i]["query"] is not None for i in cases)
    field_ok=sum(r["field_correct"] for r in rs)
    query_exact=sum(r["query_correct"] for r in rs)
    return dict(n=n,expected=expected,missing=expected-n,coverage=_rate(n,expected),
                correct=correct,acc=_rate(correct,n),acc_all_expected=_rate(correct,expected),
                invalid=invalid,invalid_rate=_rate(invalid,n),
                unknown_n=unknown_n,unknown_seen=len(unknown),unknown_correct=unknown_ok,
                unknown_acc=_rate(unknown_ok,unknown_n),
                invalid_on_unknown=sum(not r["valid"] for r in unknown),
                false_accept_on_unknown=false_unknown,ipr=_rate(false_unknown,unknown_n),
                wrong_concrete=wrong_concrete,wrong_concrete_rate=_rate(wrong_concrete,expected),
                wrong_concrete_on_known=wrong_concrete-false_unknown,
                over_abstain_known=sum(r["answered_unknown"] and not r["expected_unknown"] for r in rs),
                field_n=fields,field_correct=field_ok,field_acc=_rate(field_ok,fields),
                field_present=sum(r["field_present"] for r in rs),
                exact_query_or_correct_abstention=query_exact,
                query_or_abstention_acc=_rate(query_exact,expected),
                prompt_tokens_total=sum(r["prompt_tokens"] for r in rs),
                output_tokens_total=sum(r["output_tokens"] for r in rs),
                stop_reasons=dict(sorted(Counter(r["stop_reason"] for r in rs).items())))


def _groups(gold):
    families=defaultdict(list)
    triplets=defaultdict(list)
    for i,g in gold.items():
        name=g["group"]
        families[name].append(i)
        if name.startswith("triplet-"):
            triplets[g["world"],name].append(i)
    for key,cases in triplets.items():
        vals={gold[i]["answer"] for i in cases}
        if len(cases)!=3 or len(vals)!=3 or UNKNOWN not in vals:
            raise ValueError("malformed closed triplet: "+str(key))
    return dict(sorted(families.items())),dict(sorted(triplets.items(),key=lambda z:(_wkey(z[0][0]),z[0][1])))


def _triplet_score(lookup,groups):
    complete=correct=0
    by_family=defaultdict(Counter)
    for (_,fam),cases in groups.items():
        seen=all(c in lookup for c in cases)
        exact=seen and all(lookup[c]["correct"] for c in cases)
        complete+=seen
        correct+=exact
        by_family[fam]["expected"]+=1
        by_family[fam]["complete"]+=seen
        by_family[fam]["correct"]+=exact
    return dict(expected=len(groups),complete=complete,correct=correct,acc=_rate(correct,len(groups)),
                acc_given_complete=_rate(correct,complete),
                by_family={f:dict(d,acc=_rate(d["correct"],d["expected"])) for f,d in sorted(by_family.items())})


def _q(values,p):
    x=p*(len(values)-1)
    i=floor(x)
    return values[i]+(x-i)*(values[min(i+1,len(values)-1)]-values[i])


def _cluster_draws(n,n_boot,seed):
    rng=Random(seed)
    return [rng.choices(range(n),k=n) for _ in range(n_boot)]


def _paired(test,base,index,gold,draws,n_boot,seed):
    l,r=index[test],index[base]
    meta=dict(comparison=test+"-"+base,kind="paired_world_bootstrap",
              expected_cases=len(gold),paired_cases=len(set(l)&set(r)),
              missing_test=len(gold)-len(l),missing_reference=len(gold)-len(r),
              bootstrap_seed=seed,bootstrap_draws=n_boot)
    if len(l)!=len(gold) or len(r)!=len(gold):
        return dict(meta,status="incomplete",delta=None,delta_pp=None,ci95=None,worlds=[])
    groups=defaultdict(list)
    field_diffs=[]
    for cid,g in gold.items():
        d=int(l[cid]["correct"])-int(r[cid]["correct"])
        groups[g["world"]].append(d)
        if g["query"] is not None:
            field_diffs.append(int(l[cid]["field_correct"])-int(r[cid]["field_correct"]))
    worlds=[dict(world=w,n=len(groups[w]),delta=sum(groups[w])/len(groups[w]))
            for w in sorted(groups,key=_wkey)]
    ds=[w["delta"] for w in worlds]
    delta=sum(map(sum,groups.values()))/len(gold)
    ci=None
    if len(ds)>1:
        samples=sorted(sum(ds[j] for j in i)/len(ds) for i in draws)
        ci=[_q(samples,.025),_q(samples,.975)]
    return dict(meta,status="ok" if ci is not None else "too_few_worlds",
                delta=delta,delta_pp=100*delta,world_macro_delta=sum(ds)/len(ds),ci95=ci,
                paired_field_delta=_rate(sum(field_diffs),len(field_diffs)),worlds=worlds)


def _criterion(value,threshold,strict=False):
    return dict(value=value,threshold=threshold,operator=">" if strict else ">=",
                passed=value is not None and (value>threshold if strict else value>=threshold))


def _lower(pair):
    return None if pair["ci95"] is None else pair["ci95"][0]


def score(gold,rows,*,strong_simple="B",n_boot=5000,seed=32200):
    """Report quality and paired differences; all ten arms must be complete.

    A/B/C/D/E are distinct unguarded policies. The guarded same-method
    comparisons are descriptive ablations; they cannot rescue a primary gate.
    D/E is compared with the dev-selected B or C, never a post-hoc holdout choice.
    """
    if type(rows) not in (list,tuple):
        raise ValueError("expected inference row list")
    if type(strong_simple) is not str or strong_simple not in ("B","C"):
        raise ValueError("strong_simple must be pinned on dev to B or C")
    if type(n_boot) is not int or not 1<=n_boot<=100_000 or type(seed) is not int:
        raise ValueError("invalid world bootstrap")
    truth=_load_gold(gold)
    families,triples=_groups(truth)
    index={name:{} for name in ARMS}
    for wire in rows:
        r=_grade_row(wire,truth)
        name,cid=r["arm"],r["id"]
        if cid in index[name]:
            raise ValueError("duplicate case/arm row")
        index[name][cid]=r
    for name in ARMS:
        index[name]=dict(sorted(index[name].items()))
    arms={}
    for name,lookup in index.items():
        arms[name]=dict(_counts(lookup,truth,truth),triplets=_triplet_score(lookup,triples),
                        by_family={f:_counts(lookup,cases,truth) for f,cases in families.items()})
    missing=tuple(name for name,lookup in index.items() if len(lookup)!=len(truth))
    all_rows=not missing
    nworld=len({x["world"] for x in truth.values()})
    draws=_cluster_draws(nworld,n_boot,seed) if nworld>1 else []
    pairs=[(name,"A") for name in BASE_ARMS[1:]]
    pairs.extend((name,simple) for name in ("D","E") for simple in ("B","C"))
    pairs.extend((name+"_guard",name) for name in BASE_ARMS)
    comparisons={f"{a}-{b}":_paired(a,b,index,truth,draws,n_boot,seed) for a,b in pairs}
    science={}
    for arm in BASE_ARMS[1:]:
        a=arms[arm]
        p=comparisons[arm+"-A"]
        crit=dict(field_accuracy=_criterion(a["field_acc"],THRESHOLDS["field_accuracy"]),
                  final_accuracy=_criterion(a["acc_all_expected"],THRESHOLDS["final_accuracy"]),
                  unknown_accuracy=_criterion(a["unknown_acc"],THRESHOLDS["unknown_accuracy"]),
                  triplet_accuracy=_criterion(a["triplets"]["acc"],THRESHOLDS["triplet_accuracy"]),
                  delta_vs_A=_criterion(p["delta"],THRESHOLDS["delta_vs_A"]),
                  ci95_lower_vs_A=_criterion(_lower(p),THRESHOLDS["ci95_lower_vs_A"],True))
        science[arm]=dict(eligible=all_rows,passed=all_rows and all(x["passed"] for x in crit.values()),criteria=crit)
    neural={}
    for arm in ("D","E"):
        comparison=arm+"-"+strong_simple
        advantage=_criterion(_lower(comparisons[comparison]),0.0,True)
        neural[arm]=dict(comparison=comparison,positive_paired_lower=advantage,
                         scientific_gates_passed=science[arm]["passed"],
                         confirmed=all_rows and science[arm]["passed"] and advantage["passed"])
    return dict(schema="virtual60.v322.grade/1",
                completeness=dict(n_cases=len(truth),n_worlds=nworld,expected=len(truth)*len(ARMS),
                                  seen=len(rows),unique=len(rows),complete=all_rows,incomplete_arms=missing),
                arms=arms,comparisons=comparisons,
                gates=dict(eligible=all_rows,vs_A=science,dev_strong_simple=strong_simple,neural_claim=neural),
                rows=[r for name in ARMS for r in index[name].values()])

