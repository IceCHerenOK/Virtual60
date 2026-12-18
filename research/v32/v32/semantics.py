"""V32.0 synthetic evidence semantics and exact one-code parsing.

The symbolic control consumes public raw event tags, not language-model
outputs or a lookup of held-out answers. No model prompts should be built
from either solver's final answer object.
"""
from itertools import islice
import re

UNKNOWN = "UNKNOWN"
KINDS = frozenset({"confirm","proposal","replace","revoke","conflict","noise"})
_SCOPE = ("project","entity","field")
_EVENT = frozenset({"id","project","entity","field","kind","value","text"})
_CODE = re.compile(r"[A-Za-z][A-Za-z0-9]{1,6}",re.ASCII)
_ASCII_WHITESPACE = " \t\r\n\v\f"
MAX_EVENTS = 4_096


class SemanticsError(ValueError):
    """Malformed evaluator input; not evidence of an unresolved policy."""


def parse_code(raw):
    """Return one normalized generic answer code, or None, with no extraction."""
    if type(raw) is not str:
        return None
    token = raw.strip(_ASCII_WHITESPACE)
    return token.upper() if _CODE.fullmatch(token) else None


def _label(value):
    return type(value) is str and bool(value.strip())


def _scoped(events,scope):
    if (type(scope) is not dict or set(scope)!=set(_SCOPE)
            or not all(_label(scope[k]) for k in _SCOPE)):
        raise SemanticsError("expected exact project/entity/field scope")
    wanted = tuple(scope[k] for k in _SCOPE)
    try:
        iterator = iter(events)
    except TypeError as exc:
        raise SemanticsError("events must be a chronological iterable") from exc
    selected=[]
    used=set()
    for i,e in enumerate(islice(iterator,MAX_EVENTS+1)):
        if i>=MAX_EVENTS:
            raise SemanticsError("too many event rows")
        if (type(e) is not dict or set(e)!=_EVENT or not _label(e["id"])
                or not all(_label(e[k]) for k in _SCOPE)
                or type(e["kind"]) is not str or e["kind"] not in KINDS
                or type(e["text"]) is not str or (e["value"] is not None and not _label(e["value"]))
                or (e["kind"] in ("confirm","replace") and
                    (e["value"] is None or e["value"]==UNKNOWN))):
            raise SemanticsError("malformed synthetic event")
        if e["id"] in used:
            raise SemanticsError("duplicate event identity")
        used.add(e["id"])
        if tuple(e[k] for k in _SCOPE)==wanted:
            selected.append((i,e["id"],e["kind"],e["value"]))
    return tuple(selected)


def _verdict(answer,kind,required=()):
    return {"answer":answer,"kind":kind,"required":list(required)}


def resolve(events,scope):
    """Forward replay. No unprioritized past value survives a new epoch."""
    support={}
    marker=None
    last_revoke=None
    proposal=None
    for row in _scoped(events,scope):
        i,ident,kind,value=row
        if kind=="replace":
            support={value:row}
            marker=last_revoke=proposal=None
        elif kind=="revoke":
            support={}
            marker=proposal=None
            last_revoke=row
        elif kind=="confirm":
            previous=support.get(value)
            # If a replacement explicitly selected this value, retain that
            # stronger provenance over a later restatement of the same value.
            if previous is None or previous[2]!="replace":
                support[value]=row
        elif kind=="conflict":
            marker=row
        elif kind=="proposal":
            proposal=row
    if marker is not None or len(support)>1:
        proof=list(support.values()) if len(support)>1 else []
        if marker is not None:
            proof.append(marker)
        return _verdict(UNKNOWN,"conflict",(r[1] for r in sorted(proof)))
    if support:
        (_,ident,kind,value), = support.values()
        return _verdict(value,"replaced" if kind=="replace" else "confirmed",(ident,))
    if last_revoke is not None:
        return _verdict(UNKNOWN,"revoked",(last_revoke[1],))
    if proposal is not None:
        return _verdict(UNKNOWN,"unconfirmed",(proposal[1],))
    return _verdict(UNKNOWN,"none")


def symbolic(events,scope):
    """Independent backward control over typed events, not over ready answers.

    Find the newest explicit barrier, then reconstruct only its suffix from
    newest to oldest. This baseline does not rank model guesses or consult
    text, fixture labels, provenance output, or resolve().
    """
    latest={}
    conflict=None
    revoked=None
    proposed=None
    for pos,src,tag,data in reversed(_scoped(events,scope)):
        if tag=="replace":
            latest[data]=(pos,src,"replaced")
            break
        if tag=="revoke":
            revoked=src
            break
        if tag=="confirm" and data not in latest:
            latest[data]=(pos,src,"confirmed")
        if tag=="conflict" and conflict is None:
            conflict=(pos,src,"conflict")
        if tag=="proposal" and proposed is None:
            proposed=src
    if len(latest)>1 or conflict is not None:
        witnesses=list(latest.values()) if len(latest)>1 else []
        if conflict is not None:
            witnesses += [conflict]
        return _verdict(UNKNOWN,"conflict",[w[1] for w in sorted(witnesses)])
    if len(latest)==1:
        (value,(_,src,state)),=latest.items()
        return _verdict(value,state,[src])
    if revoked is not None:
        return _verdict(UNKNOWN,"revoked",[revoked])
    if proposed is not None:
        return _verdict(UNKNOWN,"unconfirmed",[proposed])
    return _verdict(UNKNOWN,"none")
