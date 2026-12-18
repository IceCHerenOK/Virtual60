"""Run the curated source checkout's bounded CPU checks without dependencies."""
from __future__ import annotations

import json
from pathlib import Path
import unittest

from compression.demo import run as compression_demo
from typed_memory.demo import demonstration

ROOT = Path(__file__).resolve().parent


def main() -> int:
    loader = unittest.TestLoader()
    tests = unittest.TestSuite([
        loader.discover(str(ROOT / "tests"), pattern="test_*.py"),
        loader.loadTestsFromNames(("compression.test_demo", "cognitive.test_demo")),
    ])
    outcome = unittest.TextTestRunner(verbosity=2).run(tests)
    if not outcome.wasSuccessful():
        return 1
    memory = demonstration()
    compression_demo()
    print(json.dumps({"typed_memory": memory, "tests": outcome.testsRun},
                     sort_keys=True, ensure_ascii=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
