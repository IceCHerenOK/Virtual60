"""Fresh public-use examples; only toy arithmetic and one-box simulation."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from uuid import uuid4

from .v305 import ast
from .v31a.solver import combine, learn_leaf, solve
from .v31a.store import blocked, load, save
from .workshop_b0.learn import learn
from .workshop_b0.world import Box, Rule, HANDLES, IDENTITY, apply_rule
from .workshop_b1.cache import exact, transfer
from .workshop_b1.execution import execute
from .workshop_b1.search import astar
from .v32.evidence import rank
from .v321.controller import parse_query, resolve

ROOT = Path(__file__).resolve().parents[1]


def ternary_demo():
    """Real separate interpreter launches with one newly created toy state."""
    label = "public" + uuid4().hex[:16]
    scratch = ROOT/"cognitive"/"v306"/"scratch"
    path = scratch/(label+".v305")
    existed = scratch.exists()

    def cli(*args):
        process = subprocess.run(
            [sys.executable,"-B","-E","-S","-X","utf8","-m","cognitive.v306",*args],
            cwd=ROOT, capture_output=True, check=True, timeout=30, encoding="utf-8",
        )
        return json.loads(process.stdout)

    try:
        try_learn=cli("learn",label,"demo","--budget","9")
        assert try_learn["saved"] and try_learn["status"]=="conditional_within_DSL"
        before=cli("predict",label,"2","2","2")
        changed=cli("verify",label,"demo-fault","2","2","2")
        after=cli("predict",label,"2","2","2")
        unknown=cli("predict",label,"2","2","1")
        reading=cli("inspect",label)
        assert before["status"]=="conditional_within_DSL"
        assert changed["status"]=="refuted"
        assert after["status"]=="observed" and after["value"]!=before["value"]
        assert unknown["status"]=="abstain_after_refutation"
        assert reading["observation_count"]==try_learn["observation_count"]+1
        return dict(learn_calls=try_learn["calls"],check_calls=changed["calls"],
                    predicted=before["value"],recorded=after["value"],
                    refreshed_status=reading["status"],unmeasured=unknown["status"],
                    retained_facts=reading["observation_count"])
    finally:
        if path.exists() and not path.is_symlink() and scratch.resolve()==scratch:
            path.unlink()
        if not existed and scratch.is_dir() and not scratch.is_symlink() and scratch.resolve()==scratch:
            try:
                scratch.rmdir()
            except OSError:
                # A nonempty directory may hold a different live run.
                pass


def skill_demo():
    """Learn two primitives by observations, compose, persist, then revoke one."""
    def measure_a(x):
        return (x[0]+x[2]*x[2])%3
    def measure_b(x):
        return (x[1]+1)%3

    learned=[learn_leaf(lambda i, fn=fn: fn(ast.POINTS[i])) for fn in (measure_a,measure_b)]
    assert all(proof["status"]=="conditional" for proof in learned)
    left,right=(proof["table"] for proof in learned)
    local_class={combine(op,left,right):op for op in ("add","mul")}
    target=solve(lambda i:(measure_a(ast.POINTS[i])*measure_b(ast.POINTS[i]))%3, local_class)
    assert target["status"]=="conditional" and target["payload"]=="mul"
    assert target["table"]==tuple((measure_a(x)*measure_b(x))%3 for x in ast.POINTS)

    def proof(name,kind,deps,tree,facts):
        return dict(id=name,kind=kind,deps=deps,ast=tree,facts=facts,
                    revoked=False,source="public-ternary",version="one")
    records=[proof(name,"leaf",[],json.loads(json.dumps(item["ast"])),item["facts"])
             for name,item in zip(("left","right"),learned)]
    records.append(proof("product","mul",["left","right"],None,target["facts"]))
    # The disposable directory is newly allocated under the distribution root.
    with tempfile.TemporaryDirectory(prefix="cognitive-public-",dir=ROOT) as folder:
        local=Path(folder).resolve()
        assert local.parent==ROOT
        p=local/"proof.json"
        identity=save(p,records)
        restored=load(p)
        revised=deepcopy(restored)
        still_open=next(idx for idx in range(len(ast.POINTS))
                        if idx not in {i for i,_ in restored[0]["facts"]})
        fault=[still_open,(measure_a(ast.POINTS[still_open])+1)%3]
        revised[0]["facts"].append(fault)
        revised[0]["revoked"]=True
        revised[0]["fault"]=fault
        save(p,revised,expected_digest=identity)
        after=load(p)
        no_longer_usable=blocked(after)
        assert no_longer_usable=={"left","product"}
        assert all(pair in after[0]["facts"] for pair in restored[0]["facts"])
        assert abs(len(after[0]["facts"])-len(restored[0]["facts"]))==1
    return dict(acquisition_calls=sum(p["used_probes"] for p in learned),
                composition_calls=target["used_probes"],compiled=target["payload"],
                status=target["status"],revoked_dependents=sorted(no_longer_usable),
                original_facts_preserved=True)


def workshop_demo():
    """Fresh bounded one-Box learning and translated transfer in a toy oracle."""
    recipe=(
        Rule("resize",2, 1,"local"), Rule("move",0,-1,"world"),
        Rule("turn",1, 1,"world"), Rule("move",2, 1,"local"),
        Rule("resize",0,-1,"local"), Rule("turn",2,-1,"world"),
        Rule("move",1, 1,"world"), Rule("turn",0,-1,"world"),
        Rule("resize",1, 1,"local"),
    )
    truth=dict(zip(HANDLES,recipe))
    sample=(
        Box((0,0,0),(2,5,8),IDENTITY), Box((8,2,-9),(6,2,9),(2,-1,3)),
        Box((-4,8,-2),(5,5,10),(1,3,-2)), Box((3,4,0),(1,7,9),(-3,2,1)),
    )
    def toy(handle,state,direction):
        return apply_rule(state,truth[handle],direction)
    knowledge=learn(HANDLES,toy,sample)
    assert knowledge["status"]=="identified"
    domains=knowledge["candidates"]
    start=Box((-6,15,0),(4,7,12),IDENTITY)
    goal=Box((-4,15,0),(5,7,12),(2,-1,3))
    plan=astar(start,goal,domains)
    assert plan["status"]=="plan"
    baseline=execute(start,goal,plan["plan"],plan["states"],toy,
                     expected_scope=("public-box","r1"),actual_scope=("public-box","r1"))
    assert baseline.status=="verified"
    def moved(box):
        x,y,z=box.center
        return Box((x+10,y-2,z+5),box.half,box.orientation)
    other_start,other_goal=moved(start),moved(goal)
    history=[(start,goal,plan["plan"])]
    assert exact(other_start,other_goal,history) is None
    proposal=transfer(other_start,other_goal,domains,history)
    assert proposal["plan"] is not None
    proof=astar(other_start,other_goal,domains,incumbent=proposal["plan"])
    assert proof["status"]=="plan" and proof["incumbent_status"]=="verified"
    stale=execute(other_start,other_goal,proof["plan"],proof["states"],toy,
                  expected_scope=("public-box","r1"),actual_scope=("public-box","r2"))
    assert stale.status=="stale" and stale.calls==0
    return dict(acquisition_calls=knowledge["query_calls"],plan_length=len(plan["plan"]),
                simulated_execution_calls=baseline.calls,cache_fit_checks=proposal["validation_transitions"],
                exact_cache_hit=False,translated_incumbent=True,stale_rejected_calls=stale.calls)


def language_demo():
    """Text-only ranked excerpts, and exact symbolic queries as separate tools."""
    def entry(identifier,p,when,kind,val,text):
        return dict(id=identifier,project=p,entity="Катушка",field="ярлык",
                    time=when,kind=kind,value=val,text=text)
    events=[
        entry("r7","Парус",4,"confirm","QJ54","Для катушки в «Парусе» подтвердили ярлык QJ54."),
        entry("r3","Парус",6,"replace","MV24","В «Парусе» напечатали новый ярлык катушки: MV24."),
        entry("r9","Маяк",7,"confirm","CD72","В «Маяке» для катушки подтвердили ярлык CD72."),
        entry("r1","Парус",8,"revoke",None,"Действующий ярлык катушки «Паруса» отозван."),
        entry("r5","Парус",9,"propose","FL31","Для «Паруса» предложили ярлык FL31, ещё без подтверждения."),
    ]
    inventory={"projects":["Парус","Маяк"],"entities":["Катушка"],"fields":["ярлык"],
               "intents":["current","asof"],"times":[4,6,7,8,9]}
    def admit(intent,t):
        candidate=dict(project="Парус",entity="Катушка",field="ярлык",intent=intent,time=t)
        return parse_query(json.dumps(candidate,ensure_ascii=False),inventory)
    raw_rank=rank("Какой ярлык действовал для катушки проекта «Парус»?",events)
    current=resolve(admit("current",None),events)
    historical=resolve(admit("asof",7),events)
    assert current=="UNKNOWN" and historical=="MV24"
    return dict(ranked_raw_source_ids=[x["id"] for x in raw_rank],
                historical=historical,current=current,language_model_used=False)


def all_demos():
    return dict(restart=ternary_demo(),skills=skill_demo(),workshop=workshop_demo(),evidence=language_demo())
