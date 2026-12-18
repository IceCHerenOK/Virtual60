"""Synthetic CPU fixtures only; no model/config/checkpoint loading."""

import json
import math
import unittest

import torch

if __package__:
    from . import metrics29 as m
else:
    import metrics29 as m


class ScoreTests(unittest.TestCase):
    def head(self, hidden=5, vocab=11, bias=True):
        rng = torch.Generator(device="cpu").manual_seed(29029)
        with torch.no_grad():
            head = torch.nn.Linear(hidden, vocab, bias=bias).eval()
            head.weight.copy_(torch.randn((vocab, hidden), generator=rng) / 3)
            if bias:
                head.bias.copy_(torch.randn((vocab,), generator=rng) / 3)
        return head, rng

    def fixture(self, n=10):
        head, rng = self.head()
        teacher = torch.randn((n, 5), generator=rng)
        candidate = torch.randn((n, 5), generator=rng)
        labels = torch.randint(0, 11, (n,), generator=rng)
        return head, {"original": teacher, "patch": candidate, "identity": teacher.clone()}, labels

    def test_exact_streaming_parity_odd_tiles_and_tail(self):
        head, variants, y = self.fixture()
        with torch.inference_mode():
            dense = {k: head(h) for k, h in variants.items()}
        ref = m.dense_score_positions(dense, y)
        for pb, vb in ((1, 1), (2, 4), (7, 3), (64, 8192)):
            got = m.score_positions(head, variants, y, position_block=pb, vocab_block=vb, vocab_size=11)
            for name in variants:
                a, b = got["candidates"][name], ref["candidates"][name]
                for field in ("nll_nats", "kl_nats", "target_logits", "log_z"):
                    torch.testing.assert_close(a[field], b[field], rtol=0, atol=6e-7)
                torch.testing.assert_close(a["top1_ids"], b["top1_ids"], rtol=0, atol=0)
            self.assertTrue(torch.equal(got["positions"], torch.arange(len(y))))
            self.assertTrue(torch.equal(got["target_ids"], y))
            self.assertEqual(got["candidates"]["original"]["kl_nats"].abs().max().item(), 0)
            self.assertEqual(got["candidates"]["identity"]["kl_nats"].abs().max().item(), 0)

    def test_analytical_nll_and_kl_direction_with_shifted_logits(self):
        head = torch.nn.Linear(2, 4, bias=False)
        # Teacher masses are [1,e²,e⁴,e⁶] normalized, candidate reverse. Large
        # additive offsets cancel exactly; center relative to each head's max.
        with torch.no_grad():
            head.weight.copy_(torch.tensor([[2**24, -(2**24) + 6], [2**24 + 2, -(2**24) + 4],
                                            [2**24 + 4, -(2**24) + 2], [2**24 + 6, -(2**24)]]))
        hidden = {"original": torch.tensor([[1.0, 0.0]]), "patch": torch.tensor([[0.0, 1.0]])}
        y = torch.tensor([3])
        a = m.score_positions(head, hidden, y, vocab_block=1)["candidates"]
        weights = [math.exp(-6), math.exp(-4), math.exp(-2), 1.0]
        z = math.fsum(weights)
        expected = math.fsum(p * d for p, d in zip(weights, (-6, -2, 2, 6))) / z
        self.assertAlmostEqual(a["original"]["nll_nats"].item(), math.log(z), places=13)
        self.assertAlmostEqual(a["patch"]["nll_nats"].item(), math.log(z) + 6, places=13)
        self.assertAlmostEqual(a["patch"]["kl_nats"].item(), expected, places=13)
        self.assertEqual(a["original"]["top1_ids"].item(), 3)
        self.assertEqual(a["patch"]["top1_ids"].item(), 0)

    def test_teacher_to_candidate_kl_is_not_reversed(self):
        head = torch.nn.Linear(1, 3, bias=False)
        with torch.no_grad():
            head.weight.copy_(torch.tensor([[math.log(8.0)], [0.0], [0.0]]))
        inputs = {"original": torch.zeros((1, 1)), "patch": torch.ones((1, 1))}
        x = m.score_positions(head, inputs, [0], vocab_block=2)
        actual = x["candidates"]["patch"]["kl_nats"].item()
        self.assertAlmostEqual(actual, (math.log(5 / 12) + 2 * math.log(10 / 3)) / 3, places=7)
        reverse = 0.8 * math.log(12 / 5) + 0.2 * math.log(3 / 10)
        self.assertGreater(abs(actual - reverse), 0.01)

    def test_argmax_smallest_id_cross_tile_and_ground_truth_separate(self):
        head = torch.nn.Linear(2, 6, bias=False)
        with torch.no_grad():
            head.weight.copy_(torch.tensor([[1.0, 2.0], [3.0, 3.0], [0.0, 1.0], [2.0, 3.0],
                                            [3.0, 3.0], [3.0, 4.0]]))
        hs = {"teacher": torch.tensor([[1.0, 0.0], [1.0, 0.0]]),
              "patch": torch.tensor([[1.0, 0.0], [0.0, 1.0]])}
        ids = torch.tensor([4, 5])
        got = m.score_positions(head, hs, ids, reference="teacher", vocab_block=2)
        self.assertEqual(got["candidates"]["teacher"]["top1_ids"].tolist(), [1, 1])
        self.assertEqual(got["candidates"]["patch"]["top1_ids"].tolist(), [1, 5])
        sums = m.score_hidden(head, hs, ids, reference="teacher", vocab_block=2)
        self.assertEqual(sums["candidates"]["teacher"]["top1_correct"], 0)
        self.assertEqual(sums["candidates"]["teacher"]["top1_agreement"], 2)
        self.assertEqual(sums["candidates"]["patch"]["top1_correct"], 1)
        self.assertEqual(sums["candidates"]["patch"]["top1_agreement"], 1)

    def test_mask_excludes_padding_preserves_actual_positions_and_partitions_sums(self):
        head, variants, y = self.fixture(n=70)
        kept = torch.tensor([0, 1, 15, 16, 63, 64, 69])
        mask = torch.zeros(70, dtype=torch.bool)
        mask[kept] = True
        y[~mask] = -100
        scored = m.score_hidden(head, variants, y, position_block=3, vocab_block=4, target_mask=mask)
        positions = m.score_positions(head, variants, y, target_mask=mask)["positions"]
        self.assertEqual(positions.tolist(), kept.tolist())
        for values in scored["candidates"].values():
            b = values["bands"]
            self.assertEqual([x["n_targets"] for x in b.values()], [1, 2, 2, 2])
            self.assertAlmostEqual(values["sum_bits"], math.fsum(x["sum_bits"] for x in b.values()))
            self.assertAlmostEqual(values["sum_kl_nats"], math.fsum(x["sum_kl_nats"] for x in b.values()))
        json.dumps(scored, allow_nan=False)

    def test_smoke_checks_every_vocab_id_and_input_order(self):
        head, variants, y = self.fixture()
        with torch.inference_mode():
            dense = {k: head(h).clone() for k, h in variants.items()}
        yes = m.smoke_parity(head, variants, y, dense, position_block=3, vocab_block=4, vocab_size=11)
        self.assertTrue(yes["native_logits_provided"])
        self.assertFalse(m.smoke_parity(head, variants, y)["native_logits_provided"])
        shifted = dict(variants)
        shifted["patch"] = variants["patch"].roll(1, dims=0)
        with self.assertRaisesRegex(ValueError, "parity failed"):
            m.smoke_parity(head, shifted, y, dense, vocab_block=4)
        # Change only a nonargmax/tail cell below the set of top tokens; this
        # must still fail parity even if predicted target IDs remain the same.
        with torch.inference_mode():
            dense["patch"][1, -1] -= 0.125
        with self.assertRaisesRegex(ValueError, "parity failed"):
            m.smoke_parity(head, variants, y, dense, vocab_block=4)
        head, variants, labels = self.fixture(n=33)
        with self.assertRaisesRegex(ValueError, "limited"):
            m.smoke_parity(head, variants, labels)

    def test_cross_entropy_with_multiple_blocks_does_not_repeat_reference_head(self):
        head, variants, labels = self.fixture()
        from unittest.mock import patch
        with patch.object(m.F, "linear", wraps=m.F.linear) as call:
            m.score_hidden(head, variants, labels, position_block=7, vocab_block=4)
            self.assertEqual(call.call_count, 2 * 3 * len(variants))

    def test_invalid_vocabulary_data_shape_or_targets_fail_closed(self):
        head, variants, y = self.fixture()
        for arguments in ({"vocab_size": 10}, {"vocab_block": 0}, {"position_block": 1.5},
                          {"target_mask": torch.zeros(len(y), dtype=torch.bool)},
                          {"target_mask": torch.ones(len(y), dtype=torch.int64)}, {"reference": "wrong"}):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                m.score_hidden(head, variants, y, **arguments)
        with self.assertRaisesRegex(ValueError, "targets"):
            m.score_hidden(head, variants, y.to(torch.float32))
        y[1] = -100
        with self.assertRaisesRegex(ValueError, "invalid ID"):
            m.score_hidden(head, variants, y)
        y[1] = 0
        with torch.no_grad():
            head.weight[-1, -1] = float("-inf")
        with self.assertRaisesRegex(ValueError, "nonfinite eligible logit"):
            m.score_hidden(head, variants, y, vocab_block=4)


if __name__ == "__main__":
    unittest.main()
