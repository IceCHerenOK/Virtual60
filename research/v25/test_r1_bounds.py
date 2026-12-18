"""R1: artificial distributions only. No tokenizer, decoder, corpus or model files."""
from fractions import Fraction as F
import math
import unittest

import numpy as np


from .rank_diagnostics import best_rank, copy_rule, measure
IMPL = dict(best_rank=best_rank, copy_rule=copy_rule, measure=measure)
R = (0, 1, 2)
END = 4
MASK = np.array([True, True, True, False, False, False])


def units(nums, denom=32):
    return tuple(F(n, denom) for n in nums)


def compositions(total, size):
    if size == 1:
        yield (total,)
        return
    for first in range(total + 1):
        for rest in compositions(total-first, size-1):
            yield (first, *rest)


def rank(p, y, eos):
    others = [p[i] for i in range(eos + 1) if i != y]
    return (1 + sum(p_i > p[y] for p_i in others),
            1 + sum(p_i >= p[y] for p_i in others))


def floor_at(c, h, fraction):
    return tuple((1-fraction)*h_i + fraction*c[i] if i in R else h_i for i, h_i in enumerate(h))


class RankBounds(unittest.TestCase):
    def assert_invariants(self, p, c, h):
        self.assertEqual(sum(p), 1)
        self.assertEqual(sum(p[i] for i in R), sum(h[i] for i in R))
        for i in range(len(p)):
            if i in R:
                self.assertGreaterEqual(p[i], c[i])
            else:
                self.assertEqual(p[i], h[i])

    def test_exact_simplex_grid(self):
        # Exhaustive small grids: H surplus spans R; C has compensating reserve.
        # All numbers are exact, and chosen from a positive simplex.
        for n in range(7):
            c = units((1, 2, 1, 3, 5, 20))
            for excess in compositions(n, len(R)):
                h = tuple(c[i]+F(excess[i],32) if i in R else
                          c[i]-F(n,32) if i == 5 else c[i] for i in range(len(c)))
                for a in (F(0), F(1,8), F(1)):
                    floor = floor_at(c, h, a)
                    lower = [[], [], []]
                    upper = [[], [], []]
                    for w in compositions(n if a else 0, len(R)):
                        p = tuple(p_i+a*F(w[i],32) if i in R else p_i for i,p_i in enumerate(floor))
                        self.assert_invariants(p, c, h)
                        for y in R:
                            lo, hi = rank(p, y, END)
                            lower[y].append(lo)
                            upper[y].append(hi)
                    for y in R:
                        py = floor[y] + a*F(n,32)
                        oracle = list(floor)
                        oracle[y] = py
                        want = (min(lower[y]), min(upper[y]))
                        self.assertEqual(rank(oracle, y, END), want)
                        self.assertEqual(IMPL["best_rank"](np.array(floor[:END+1], dtype=object), y, py), want)

    def test_eos_included_reserved_excluded_and_top1_tie(self):
        c = units((1, 2, 1, 3, 5, 20))
        h = units((4, 2, 2, 3, 5, 16))
        floor = floor_at(c, h, F(1))
        z = np.array(floor[:END+1], dtype=object)
        self.assertEqual(IMPL["best_rank"](z, 0, F(5,32)), (1, 2))  # equal to EOS
        self.assertEqual(IMPL["best_rank"](z, 1, F(6,32)), (1, 1))
        self.assertEqual(IMPL["best_rank"](np.array(floor,dtype=object),1,F(6,32)),(2,2))
        hf, cf = np.array(h, dtype=float), np.array(c, dtype=float)
        self.assertEqual(IMPL["measure"](cf, hf, np.array([3]), 0, MASK, END)["all_free_oracle_top1"], 1)

    def test_exact_tie_at_generation_top40_and_zero_excess(self):
        h = np.array([2]*39 + [1,1,4], dtype=float) / 84
        y, eos = 39, 40
        mask = np.arange(h.size) == y
        self.assertEqual(IMPL["best_rank"](h[:eos+1], y, h[y]), (40,41))
        result = IMPL["measure"](h, h, np.array([39,40,41]), y, mask, eos)
        self.assertEqual(result["changed"], 0)
        self.assertEqual(result["prefix_copy_top40"], 1)
        self.assertEqual(result["prefix_copy_tie40"], 1)
        for key in ("H", "all_free_oracle", "one_eighth_oracle", "uniform"):
            self.assertEqual(result[key+"_top40"], 1)
            self.assertEqual(result[key+"_tie40"], 1)

    def test_copy_repeats_and_changing_the_suffix(self):
        pc = np.array(units((1,2,1,3,5,20)), dtype=float)
        h = np.array(units((4,2,2,3,5,16)), dtype=float)
        # Repeated ID 0 gets 1/4 and 1/2; ID 1 gets 1. EOS/reserve are excluded.
        prefix = [0] + [3]*30 + [4,0] + [3]*30 + [5,1]
        rows = [np.array(prefix + [2,0,1]), np.array(prefix + [0,2,2])]
        alpha = F(1,8)
        floor = list(floor_at(units((1,2,1,3,5,20)),units((4,2,2,3,5,16)),alpha))
        mass = alpha * F(4,32)
        for uniform, w in [(False, (F(3,7), F(4,7))), (True, (F(2,3), F(1,3)))]:
            a, b = [IMPL["copy_rule"](pc,h,row[:len(prefix)],MASK,uniform=uniform) for row in rows]
            np.testing.assert_array_equal(a,b)
            np.testing.assert_array_equal(a[~MASK],h[~MASK])
            self.assertTrue((a[MASK] >= pc[MASK]).all())
            self.assertAlmostEqual(float(a[MASK].sum()),float(h[MASK].sum()),places=15)
            expect = [floor[0]+mass*w[0], floor[1]+mass*w[1], *floor[2:]]
            np.testing.assert_allclose(a, np.array(expect,dtype=float), rtol=2e-15, atol=0)
        outcome = IMPL["measure"](pc,h,rows[0][:len(prefix)],2,MASK,END)
        self.assertGreater(outcome["delta_copy_bpt"],0)
        self.assertEqual(outcome["delta_copy_bpt"],outcome["delta_uniform_bpt"])

    def test_no_rare_prefix_or_no_rare_mass(self):
        c = np.array(units((1,2,1,3,5,20)),dtype=float)
        h = np.array(units((4,2,2,3,5,16)),dtype=float)
        for uniform in (False,True):
            np.testing.assert_array_equal(IMPL["copy_rule"](c,h,np.array([3,4,5]),MASK,uniform=uniform),h)
            np.testing.assert_array_equal(IMPL["copy_rule"](h,h,np.array([0,1,1]),MASK,uniform=uniform),h)


if __name__ == "__main__":
    unittest.main()
