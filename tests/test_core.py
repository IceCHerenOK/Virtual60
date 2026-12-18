from dataclasses import FrozenInstanceError
import json
import unittest

from typed_memory import Event, Ledger, LedgerError, Scope
from typed_memory.core import MAX_EVENTS

P = Scope("atlas", "tile", "material")
Q = Scope("atlas-other", "tile", "material")
R = Scope("atlas", "tile", "batch")


class ResolverTests(unittest.TestCase):
    def assertError(self, code, function, *args):
        with self.assertRaises(LedgerError) as found:
            function(*args)
        self.assertEqual(found.exception.code, code)

    def test_exact_scope_and_no_cross_project_fallback(self):
        log = Ledger()
        self.assertEqual(log.resolve(P).status, "unknown")
        log.append(Event("one", P, "set", "ceramic"))
        self.assertEqual(log.resolve(P).value, "ceramic")
        self.assertEqual(log.resolve(Q).reason, "not_observed")
        self.assertEqual(log.resolve(R).evidence_ids, ())
        log.append(Event("two", Q, "set", False))
        self.assertIs(log.resolve(Q).value, False)
        self.assertEqual(log.resolve(P).evidence_ids, ("one",))

    def test_proposal_not_fact_but_confirmation_pins_both_sources(self):
        log = Ledger()
        log.append(Event("draft", P, "propose", "resin"))
        tentative = log.resolve(P)
        self.assertEqual((tentative.status, tentative.value, tentative.pending_id),
                         ("unknown", None, "draft"))
        known = log.append(Event("verified", P, "confirm", target="draft"))
        self.assertEqual((known.status, known.value, known.evidence_ids, known.pending_id),
                         ("known", "resin", ("draft", "verified"), None))

    def test_stale_proposals_are_rejected_without_state_change(self):
        log = Ledger()
        log.append(Event("older", P, "propose", "glass"))
        log.append(Event("newer", P, "propose", "acrylic"))
        before = log.to_bytes()
        self.assertError("stale_target", log.append,
                         Event("reject-a", P, "confirm", target="older"))
        self.assertEqual(log.to_bytes(), before)
        log.append(Event("change", P, "set", "paper"))
        current = log.resolve(P)
        self.assertError("stale_target", log.append,
                         Event("reject-b", P, "confirm", target="newer"))
        self.assertEqual(log.resolve(P), current)

    def test_cross_scope_confirmation_even_of_real_event_is_not_valid(self):
        log = Ledger()
        log.append(Event("draft", P, "propose", 5))
        self.assertError("invalid_target", log.append,
                         Event("other-confirm", Q, "confirm", target="draft"))
        self.assertEqual(len(log.events), 1)
        self.assertEqual(log.resolve(Q).status, "unknown")

    def test_retraction_does_not_restore_superseded_value(self):
        log = Ledger()
        for event in (Event("initial", P, "set", "A"), Event("current", P, "set", "B"),
                      Event("undo-claim", P, "retract", target="current")):
            log.append(event)
        answer = log.resolve(P)
        self.assertEqual((answer.status, answer.value, answer.evidence_ids, answer.reason),
                         ("unknown", None, ("current", "undo-claim"), "retracted"))
        self.assertEqual(log.events[0].value, "A")  # history retained, not current
        self.assertError("stale_target", log.append,
                         Event("no-action", P, "retract", target="initial"))

    def test_retract_pending_keeps_confirmed_state_and_clear_is_explicit(self):
        log = Ledger()
        for event in (Event("old", P, "set", ""), Event("pending", P, "propose", 0),
                      Event("withdraw", P, "retract", target="pending")):
            log.append(event)
        self.assertEqual((log.resolve(P).status, log.resolve(P).value, log.resolve(P).pending_id),
                         ("known", "", None))
        log.append(Event("explicit-clear", P, "clear"))
        self.assertEqual((log.resolve(P).status, log.resolve(P).reason), ("unknown", "cleared"))
        self.assertEqual(log.resolve(P).evidence_ids, ("explicit-clear",))

    def test_reopen_is_canonical_and_preserves_known_unknown_tentative(self):
        log = Ledger()
        for event in (Event("label", P, "set", "Матовое"),
                      Event("tentative", Q, "propose", 17), Event("clear", R, "clear")):
            log.append(event)
        raw = log.to_bytes()
        copy = Ledger.from_bytes(raw)
        self.assertEqual(copy.events, log.events)
        self.assertEqual(copy.to_bytes(), raw)
        for scope in (P, Q, R):
            self.assertEqual(copy.resolve(scope), log.resolve(scope))
        with self.assertRaises(FrozenInstanceError):
            copy.events[0].value = "not accepted"

    def test_snapshot_rejects_tamper_trailing_bytes_and_bad_version(self):
        log = Ledger()
        log.append(Event("label", P, "set", "A"))
        frame = log.to_bytes()
        self.assertError("checksum", Ledger.from_bytes, frame.replace(b'"value":"A"', b'"value":"B"'))
        self.assertError("noncanonical", Ledger.from_bytes, frame + b"\n")
        self.assertError("invalid_snapshot", Ledger.from_bytes, frame.replace(b"ledger/1",b"ledger/2"))
        self.assertError("invalid_json", Ledger.from_bytes, b"\xff")

    def test_strict_json_and_typed_field_rejections(self):
        self.assertError("invalid_json", Ledger.from_events_json, b'[{"id":"a","id":"b"}]')
        self.assertError("invalid_json", Ledger.from_events_json, b"[NaN]")
        for value in (None, {}, [1], 0.5, 2**53, "\ud800", "x"*513):
            self.assertError("invalid_value", Event, "abc", P, "set", value)
        self.assertError("invalid_id", Scope, "bad/path", "tile", "material")
        raw = json.dumps([{"id":"1","scope":P.as_dict(),"kind":"clear","value":None}]).encode("utf-8")
        self.assertError("invalid_event", Ledger.from_events_json, raw)

    def test_global_event_id_and_bounded_history(self):
        log = Ledger()
        log.append(Event("duplicate", P, "set", 1))
        self.assertError("duplicate_id", log.append, Event("duplicate", Q, "set", 2))
        for i in range(MAX_EVENTS-1):
            log.append(Event(f"row-{i}", P, "set", i))
        self.assertError("limit", log.append, Event("overflow", P, "set", 0))
        self.assertEqual(len(log.events), MAX_EVENTS)


if __name__ == "__main__":
    unittest.main()
