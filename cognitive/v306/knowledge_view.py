"""Read-only V30.6 knowledge view over verified V30.5 Procedure data.

No host code execution, catalogue reconstruction, invented precision, or
historical migration. A V30.5 receipt only attributes observations to the
pinned source/revision chosen by the trusted caller; local SHA-256 integrity
does not authenticate a tool or prove a caller really measured each value.
"""
from __future__ import annotations

import hashlib
import json
import re

from ..v305 import ast
from ..v305.evidence import Procedure, load

SCHEMA="virtual60.v306.knowledge-view/1"
_LABEL=re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}",re.ASCII)
_TERMS=("0","1","2","a","b","c")
_TERNARY_INDEX={p:i for i,p in enumerate(ast.POINTS)}


def _procedure(procedure):
    if type(procedure) is not Procedure:
        raise TypeError("expected a V305 Procedure received from the strict loader")
    return procedure


def _identifier(value):
    if type(value) is not str or not _LABEL.fullmatch(value):
        raise ValueError("invalid view resource identifier")
    return value


def _fact_id(p,point,value):
    raw=json.dumps([p.source,p.revision,point,value],ensure_ascii=True,separators=(",",":")).encode("ascii")
    return "fact-"+hashlib.sha256(raw).hexdigest()


def _describe_ast(procedure):
    tree=procedure._model  # Frozen v305 exposes only the codec and bound evaluator publicly.
    prefix=ast.prefix_opcodes(tree)  # independently validates exact bounded AST shape
    idx=0
    def render():
        nonlocal idx
        opcode=prefix[idx]
        idx+=1
        if opcode in (ast.ADD,ast.MUL):
            operator=" + " if opcode==ast.ADD else " × "
            left,right=render(),render()
            return "("+left+operator+right+")"
        return _TERMS[opcode]
    expression=render()
    return dict(format="virtual60.ast-prefix-v1",prefix_opcodes=list(prefix),
                expression=expression,node_count=len(prefix),
                sandbox="bounded arithmetic interpreter on F3 only")


def read_point(procedure,point):
    """The bounded validated artifact query, with status and local facts intact."""
    p=_procedure(procedure)
    result=p.query(point)
    point=tuple(point)
    is_exact=result.status in ("observed","exact_all_27")
    return dict(point=list(point),value=result.value,status=result.status,
                is_exact=is_exact,scope="recorded_point" if is_exact else "unobserved_point",
                fact_id=_fact_id(p,point,result.value) if is_exact else None,
                artifact_status=p.status)


def normalize_procedure(procedure,*,resource_id=None,surviving_count=None,point=None):
    """Return one JSON-safe document, with unknown fields explicit.

    When supplied, surviving_count is *caller-provided* search metadata.
    V305 does not persist that count; a compact AST is not proof of uniqueness.
    This function assumes its Procedure came from strict v305 read or write.
    """
    p=_procedure(procedure)
    ident=_identifier(resource_id) if resource_id is not None else "v305:"+p.sha256
    if surviving_count is not None and (type(surviving_count) is not int or
                                         not 0<=surviving_count<=3**27):
        raise ValueError("surviving_count must be a nonnegative finite candidate count")
    obs=[]
    exceptions=[]
    for position,value in p.observations:
        fid=_fact_id(p,position,value)
        obs.append(dict(id=fid,point=list(position),value=value,status="observed",
                        provenance="exact value in the bound V305 receipt"))
        expected=p.signature[_TERNARY_INDEX[position]]
        if expected!=value:
            exceptions.append(dict(fact_id=fid,point=list(position),observed_value=value,
                                   candidate_value=expected,status="refuted_candidate_at_point"))
    revoked=p.status=="refuted"
    executable=dict(kind="bounded_ast" if p.codec=="ast" else "bounded_lookup",
                    enabled_for_unobserved_prediction=not revoked and not p.exact_all_27,
                    host_code_execution=False)
    if p.codec=="ast":
        executable["ast"]=_describe_ast(p)
    scope=dict(domain="F3^3",domain_points=27,observed_points=len(obs),
               complete_observations=p.exact_all_27,
               exact_authority="recorded points for this source and revision",
               unobserved=("no_unobserved_points" if p.exact_all_27 else
                           "abstain_after_refutation" if revoked else p.prior_kind))
    assumptions=["binding must match an independently pinned source and revision"]
    if p.prior_kind=="conditional_within_DSL" and not revoked and not p.exact_all_27:
        assumptions.append("unobserved answers depend on the bounded V305 DSL assumption")
    if p.prior_kind=="provisional" and not revoked and not p.exact_all_27:
        assumptions.append("unobserved answers are predictions, not confirmed facts")
    view=dict(schema=SCHEMA,id=ident,type="ast_procedure" if p.codec=="ast" else "table_procedure",
              status=p.status,version={"artifact_format":"V305/1","source_revision":p.revision},
              source={"id":p.source,"revision":p.revision,"bound":True,
                      "integrity_sha256":p.sha256,
                      "integrity_limit":"checksum, not source authentication"},
              scope=scope,executable=executable,observed_facts=obs,
              alternatives={"surviving_count":surviving_count,
                            "origin":"caller_supplied" if surviving_count is not None else "not_stored"},
              exceptions=exceptions,dependencies={"fact_ids":[f["id"] for f in obs],
                                                "assumptions":assumptions},
              cost={"artifact_bytes":p.artifact_bytes,"payload_bytes":p.payload_bytes},
              revocation={"revoked":revoked,"recorded_facts_retained":True,
                          "reason":"measured value disagrees with candidate" if revoked else None,
                          "revoked_at":None})
    if point is not None:
        view["query"]=read_point(p,point)
    return view


knowledge_view=normalize_procedure


def read_knowledge_view(path,*,source,revision,resource_id=None,surviving_count=None,point=None):
    """Read the exact frozen binary artifact using caller-pinned identity."""
    return normalize_procedure(load(path,source=source,revision=revision),
                               resource_id=resource_id,surviving_count=surviving_count,point=point)
