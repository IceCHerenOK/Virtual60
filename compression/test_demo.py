"""Tests compare small exact exhaustions and independent arithmetic identities."""
from fractions import Fraction
import unittest

from .demo import capacity_bytes, fit_bias, hadamard_ramp_entry, kron_sum_entry, relative_output_sse


def dense_product(factors):
    # Independent reference: block multiplication, not radix address lookup.
    previous = ((1,),)
    for factor in factors:
        previous = tuple(tuple(p * q for p in row for q in small_row)
                         for row in previous for small_row in factor)
    return previous


def dense_sylvester(side):
    matrix = ((1,),)
    while len(matrix) < side:
        matrix = (tuple(row + row for row in matrix)
                  + tuple(row + tuple(-x for x in row) for row in matrix))
    return matrix


class DemoTests(unittest.TestCase):
    def test_information_bound(self):
        self.assertEqual(capacity_bytes(0, 16), 0)
        self.assertEqual(capacity_bytes(9, 1), 2)
        self.assertEqual(capacity_bytes(10 ** 9, 16), 2_000_000_000)
        self.assertEqual(capacity_bytes(10 ** 18, 16), 2_000_000_000_000_000_000)
        with self.assertRaises(ValueError):
            capacity_bytes(True, 16)

    def test_kron_matches_complete_asymmetric_reference(self):
        products = (
            (((1, -2), (3, 0)), ((4, 5, -1), (2, 6, 3), (0, 1, 2))),
            (((0, 1), (-1, 2)), ((2, 1, 1), (3, 4, 5), (1, -2, 1))),
        )
        da, db = (dense_product(factors) for factors in products)
        for row in range(6):
            for col in range(6):
                self.assertEqual(kron_sum_entry(products, row, col),
                                 da[row][col] + db[row][col])

    def test_kron_large_identity_and_invalid_shape(self):
        identity = tuple(tuple(int(i == j) for j in range(8)) for i in range(8))
        side = 8 ** 10
        terms = ((identity,) * 10,) * 4
        self.assertEqual(side * side, 2 ** 60)
        self.assertEqual(kron_sum_entry(terms, side - 1, side - 1), 4)
        self.assertEqual(kron_sum_entry(terms, side - 1, side - 2), 0)
        with self.assertRaises(ValueError):
            kron_sum_entry(terms, side, 0)
        with self.assertRaises(ValueError):
            kron_sum_entry((terms[0], (identity,)), 0, 0)

    def test_hadamard_ramp_matches_dense_integer_transform(self):
        for side in (1, 2, 4, 8):
            h = dense_sylvester(side)
            for row in range(side):
                for col in range(side):
                    expected = sum(h[row][i] * h[col][j] * (i - j + 1)
                                   for i in range(side) for j in range(i + 1))
                    self.assertEqual(hadamard_ramp_entry(side, row, col), expected)
        n = 64
        self.assertEqual(hadamard_ramp_entry(n, 0, 0), n * (n + 1) * (n + 2) // 6)
        with self.assertRaises(ValueError):
            hadamard_ramp_entry(12, 0, 0)

    def test_bias_helps_only_the_matching_synthetic_regime(self):
        teacher = ((3, 1), (2, -2))
        approx = ((2, 1), (1, -2))
        correction = fit_bias(teacher, approx, ((3, -2), (3, 0), (3, 2)))
        self.assertEqual(correction, (Fraction(3), Fraction(3)))
        same = ((3, 3), (3, 5))
        shifted = ((-3, 3), (-3, 5))
        self.assertGreater(relative_output_sse(teacher, approx, same), 0)
        self.assertEqual(relative_output_sse(teacher, approx, same, bias=correction), 0)
        self.assertEqual(relative_output_sse(teacher, approx, shifted, bias=correction),
                         4 * relative_output_sse(teacher, approx, shifted))
        with self.assertRaises(ValueError):
            relative_output_sse(teacher, approx, ((0, 0),))


if __name__ == "__main__":
    unittest.main()
