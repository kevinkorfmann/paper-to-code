import math
import unittest

from demo import fixture, summarize


class Showcase(unittest.TestCase):
    def setUp(self):
        self.ts = fixture()
        self.rows = summarize(self.ts)

    def test_one_tree_two_sites(self):
        self.assertEqual((self.ts.num_trees, self.ts.num_sites), (1, 2))

    def test_physical_positions_and_s_differ(self):
        self.assertEqual([row[:2] for row in self.rows], [(1, 1), (1, 2), (0, 0)])

    def test_pairwise_differences_by_enumeration(self):
        from itertools import combinations
        counts = [sum(a != b for a, b in combinations(v.genotypes, 2))
                  for v in self.ts.variants()]
        self.assertEqual(counts, [8, 12])
        for row, n in zip(self.rows, counts):
            self.assertAlmostEqual(row[2], n / 15)

    def test_d_sign_follows_numerator(self):
        self.assertGreater(self.rows[0][3], 0)
        self.assertLess(self.rows[1][3], 0)
        h = sum(1 / i for i in range(1, 6))
        self.assertGreater(self.rows[1][2] - 1 / h, 0)

    def test_empty_window_is_undefined(self):
        self.assertTrue(math.isnan(self.rows[2][3]))


if __name__ == "__main__":
    unittest.main()
