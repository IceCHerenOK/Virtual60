"""Virtual60 V30.6 public bounded synthetic CLI. No shell, external tool or code execution."""
from argparse import ArgumentParser
import json
import sys


class UsageError(ValueError):
    pass


class Parser(ArgumentParser):
    def error(self, message):
        raise UsageError(message)


def _trit(raw):
    if raw not in ("0","1","2"):
        raise UsageError("each point coordinate must be 0, 1, or 2")
    return int(raw)


def _budget(raw):
    if raw not in tuple(str(i) for i in range(10)):
        raise UsageError("budget must be a whole number from 0 to 9")
    return int(raw)


def _parser():
    parser = Parser(
        prog="python -B -X utf8 -m cognitive.v306",
        description="Learn and audit a bounded synthetic function over ternary triples. "
                    "Operations return JSON; no external tools, arbitrary code, or URLs.",
    )
    actions = parser.add_subparsers(dest="command", metavar="COMMAND", required=True)
    learn = actions.add_parser("learn",help="measure and create one new local procedure")
    learn.add_argument("state",metavar="STATE")
    learn.add_argument("fixture",nargs="?",default="demo",choices=("demo",))
    learn.add_argument("--budget",type=_budget,default=9,
                       help="maximum admitted synthetic measurements, 0..9 (default 9)")
    inspect = actions.add_parser("inspect",help="read the current procedure and acquired evidence")
    inspect.add_argument("state",metavar="STATE")
    predict = actions.add_parser("predict",help="look up a measured fact or make a scoped prediction")
    predict.add_argument("state",metavar="STATE")
    predict.add_argument("point",type=_trit,nargs=3,metavar="TRIT")
    explain = actions.add_parser("explain",help="show scope, expression and supporting observations")
    explain.add_argument("state",metavar="STATE")
    explain.add_argument("point",type=_trit,nargs="*",metavar="TRIT")
    verify = actions.add_parser("verify",help="measure and persist a new point; revoke if it contradicts")
    verify.add_argument("state",metavar="STATE")
    verify.add_argument("fixture",choices=("demo","demo-fault"))
    verify.add_argument("point",type=_trit,nargs=3,metavar="TRIT")
    memory = actions.add_parser("memory",help="inspect one artifact or list local artifacts")
    memory.add_argument("state",nargs="?",metavar="STATE")
    parser.epilog = "STATE is a local identifier, never a path. Run from the distribution root."
    return parser


def _result(command, status, state=None, **fields):
    result = {"command":command,"status":status}
    if state is not None:
        result["state"] = state
    result.update(fields)
    return result


def _detail(procedure, view):
    # The binary frame's actual accounting is kept separate from the codec payload.
    return dict(artifact_sha256=procedure.sha256, bytes=procedure.artifact_bytes,
                payload_bytes=procedure.payload_bytes, observations=procedure.observations,
                observation_count=len(procedure.observations), source=procedure.source,
                revision=procedure.revision, view=view)


def _domain_error(exc):
    return {"status":exc.status if isinstance(getattr(exc,"status",None),str) else "unavailable",
            "error":str(exc) if isinstance(getattr(exc,"status",None),str) else
                    "local state is not available"}


def _run(args):
    from ..v305.evidence import EvidenceError
    from .engine import EngineError, learn, verify
    from .knowledge_view import normalize_procedure
    from .state import StateStore, StateError

    # Coarse CLI validation is not the path boundary: StateStore independently
    # checks paths, symlinks, revision pins and atomic writes.
    command,state = args.command,args.state
    if command == "explain" and len(args.point) not in (0,3):
        raise UsageError("explain expects no point or exactly three trits")
    known_errors = (StateError,EvidenceError,EngineError,OSError)
    try:
        store = StateStore()
        if command == "memory" and state is None:
            return _result(command,"ok",states=store.labels()),0

        # Validate a user-supplied label before spending synthetic measurements.
        path = store.path(state)
        if command == "learn":
            if path.exists():
                return _result(command,"exists",state,error="state already exists",calls=0,saved=False),2
            learned = learn(args.fixture,budget=args.budget)
            trace = [{"point":row.point,"value":row.value,
                      "candidates_before":row.n_candidates_before,
                      "candidates_after":row.n_candidates_after} for row in learned.trace]
            info = dict(fixture=args.fixture,budget=args.budget,calls=len(trace),trace=trace,
                        candidate_count=learned.candidate_count,observations=learned.observations)
            if learned.artifact is None:
                return _result(command,learned.status,state,saved=False,**info),0
            try:
                current = store.create(state,learned.artifact)
            except known_errors as exc:
                info.update(_domain_error(exc),saved=False)
                return _result(command,info.pop("status"),state,**info),2
            view = normalize_procedure(current,resource_id=state,surviving_count=learned.candidate_count)
            info.update(_detail(current,view),saved=True)
            return _result(command,current.status,state,**info),0

        current = store.load(state)
        if command in ("inspect","memory","explain"):
            point = tuple(args.point) if command == "explain" and args.point else None
            view = normalize_procedure(current,resource_id=state,point=point)
            return _result(command,current.status,state,**_detail(current,view)),0

        point = tuple(args.point)
        if command == "predict":
            answer = current.query(point)
            return _result(command,answer.status,state,point=point,value=answer.value,calls=0,
                           procedure_status=current.status,artifact_sha256=current.sha256),0

        if command == "verify":
            receipt = verify(current,args.fixture,point)
            info = dict(fixture=args.fixture,point=receipt.point,actual=receipt.value,
                        predicted=receipt.predicted,comparison=receipt.comparison,calls=1)
            try:
                changed = store.observe(state,receipt)
            except known_errors as exc:
                info.update(_domain_error(exc),saved=False)
                return _result(command,info.pop("status"),state,**info),2
            view = normalize_procedure(changed,resource_id=state,point=point)
            info.update(_detail(changed,view),saved=True)
            return _result(command,changed.status,state,**info),0
    except known_errors as exc:
        # Never echo an unvalidated path as a state identifier.
        return _result(command,**_domain_error(exc),calls=0,saved=False),2
    raise AssertionError("unrecognized parsed operation")


def main(argv=None):
    """Return a CLI exit code; no work happens on import."""
    args = list(sys.argv[1:] if argv is None else argv)
    parser = _parser()
    if not args:
        parser.print_help()
        return 0
    try:
        parsed = parser.parse_args(args)
        result,code = _run(parsed)
    except UsageError as exc:
        result,code = _result(None,"invalid_arguments",error=str(exc),calls=0,saved=False),2
    print(json.dumps(result,ensure_ascii=False,allow_nan=False))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
