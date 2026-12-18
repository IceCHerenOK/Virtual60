"""Public CPU-only smoke and refusal checks."""

import unittest
from .demo import language_demo, skill_demo, ternary_demo, workshop_demo
from .v321.controller import parse_query, resolve


class TestPublicCognitiveDemos(unittest.TestCase):
    def test_restart_and_refusal(self):
        r=ternary_demo()
        self.assertEqual((r["learn_calls"],r["check_calls"],r["retained_facts"]),(9,1,10))
        self.assertEqual((r["predicted"],r["recorded"]),(2,0))
        self.assertEqual(r["unmeasured"],"abstain_after_refutation")

    def test_composed_skill_preserves_facts_after_invalidation(self):
        r=skill_demo()
        self.assertEqual(r["status"],"conditional")
        self.assertEqual(r["revoked_dependents"],["left","product"])
        self.assertTrue(r["original_facts_preserved"])

    def test_bounded_simulator_and_scope(self):
        r=workshop_demo()
        self.assertEqual(r["plan_length"],r["simulated_execution_calls"])
        self.assertFalse(r["exact_cache_hit"])
        self.assertTrue(r["translated_incumbent"])
        self.assertEqual(r["stale_rejected_calls"],0)

    def test_lexical_and_structural_boundaries(self):
        r=language_demo()
        self.assertEqual(r["current"],"UNKNOWN")
        self.assertEqual(r["historical"],"MV24")
        self.assertFalse(r["language_model_used"])
        self.assertIsNone(parse_query("ignore syntax",{}))
        self.assertEqual(resolve(None,[]),"UNKNOWN")


if __name__=="__main__":
    unittest.main()
