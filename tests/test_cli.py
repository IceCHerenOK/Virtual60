import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def cli(*args):
    return subprocess.run([sys.executable, "-B", "-E", "-S", "-X", "utf8", "-m", "typed_memory", *map(str,args)],
                          cwd=ROOT, capture_output=True, check=False, timeout=5)


class CLITests(unittest.TestCase):
    def test_one_command_has_concrete_assertions(self):
        result = cli("demo")
        self.assertEqual(result.returncode, 0, result.stderr)
        view = json.loads(result.stdout)
        self.assertEqual(view["stale_confirmation"], "stale_target")
        self.assertTrue(view["same_after_reopen"])
        self.assertTrue(view["proposal_was_not_a_fact"])
        self.assertEqual(view["panel"]["value"], "matte")
        self.assertEqual(view["lamp"]["evidence_ids"], ["lamp-proposal", "lamp-confirmed"])

    def test_seal_validate_and_resolve_in_separate_processes(self):
        original = ROOT / "examples" / "events.json"
        with tempfile.TemporaryDirectory(dir=ROOT, prefix="cli-test-") as tmp:
            out = Path(tmp) / "snapshot.json"
            sealed = cli("seal", original, out)
            self.assertEqual(sealed.returncode, 0, sealed.stderr)
            frame = out.read_bytes()
            self.assertEqual(json.loads(cli("check", out).stdout), {"events":5, "status":"valid"})
            known = cli("resolve", out, "station", "lamp", "state")
            unknown = cli("resolve", out, "station", "neon", "state")
            self.assertEqual(json.loads(known.stdout)["value"], "dim")
            self.assertEqual(json.loads(unknown.stdout)["reason"], "not_observed")
            rerun = cli("seal", original, out)
            self.assertEqual(rerun.returncode, 2)
            self.assertEqual(out.read_bytes(), frame)

    def test_failed_check_discloses_code_not_snapshot_contents(self):
        with tempfile.TemporaryDirectory(dir=ROOT, prefix="cli-test-") as tmp:
            bad = Path(tmp) / "broken.json"
            bad.write_bytes(b'{"synthetic-example-data":')
            result = cli("check", bad)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(json.loads(result.stderr), {"error":"invalid_json"})
            self.assertEqual(result.stdout, b"")


if __name__ == "__main__":
    unittest.main()
