"""Offline demonstration, one-shot snapshot creation, and exact-scope query."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .core import Ledger, LedgerError, MAX_BYTES, Scope
from .demo import demonstration


def _read(path: Path) -> bytes:
    with path.open("rb") as f:
        return f.read(MAX_BYTES + 1)


def _parser() -> argparse.ArgumentParser:
    tool = argparse.ArgumentParser(prog="python -m typed_memory")
    commands = tool.add_subparsers(dest="command", required=True)
    commands.add_parser("demo", help="run a small synthetic verification")
    seal = commands.add_parser("seal", help="replay events and create a new canonical snapshot")
    seal.add_argument("events", type=Path)
    seal.add_argument("output", type=Path)
    check = commands.add_parser("check", help="verify and replay a snapshot")
    check.add_argument("snapshot", type=Path)
    query = commands.add_parser("resolve", help="get an exact scoped answer from a snapshot")
    query.add_argument("snapshot", type=Path)
    query.add_argument("project")
    query.add_argument("entity")
    query.add_argument("field")
    return tool


def main(args: list[str] | None = None) -> int:
    q = _parser().parse_args(args)
    try:
        if q.command == "demo":
            out = demonstration()
        elif q.command == "seal":
            log = Ledger.from_events_json(_read(q.events))
            with q.output.open("xb") as f:
                f.write(log.to_bytes())
            out = {"status": "sealed", "events": len(log.events)}
        else:
            log = Ledger.from_bytes(_read(q.snapshot))
            if q.command == "check":
                out = {"status": "valid", "events": len(log.events)}
            else:
                out = log.resolve(Scope(q.project, q.entity, q.field)).as_dict()
        print(json.dumps(out, ensure_ascii=True, sort_keys=True))
        return 0
    except (LedgerError, OSError) as exc:
        code = exc.code if isinstance(exc, LedgerError) else "file_error"
        print(json.dumps({"error": code}, sort_keys=True), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
