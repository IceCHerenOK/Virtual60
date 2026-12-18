from dataclasses import replace
import unittest
from unittest.mock import patch

from typed_memory import Ledger
from typed_memory.demo import demonstration


class DemoGuardTests(unittest.TestCase):
    def test_equal_but_wrong_values_before_and_after_reopen_fail(self):
        class WrongPanelLedger(Ledger):
            def resolve(self, scope):
                right = super().resolve(scope)
                if scope.entity == "north-panel" and right.status == "known":
                    return replace(right, value="wrong-finish")
                return right

        with patch("typed_memory.demo.Ledger", WrongPanelLedger):
            with self.assertRaisesRegex(RuntimeError, "demo invariant failed"):
                demonstration()
