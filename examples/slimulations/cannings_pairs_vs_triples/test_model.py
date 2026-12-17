"""Exact family-size calculations and integration checks for the SLiM toy."""
import math
import os
from pathlib import Path
import subprocess
import unittest

FAMILIES = ([2] * 50 + [0] * 50, [10] + [2] * 5 + [1] * 80 + [0] * 14)


def probability(families, k):
    return sum(math.comb(n, k) for n in families) / math.comb(sum(families), k)


class TestModel(unittest.TestCase):
    def test_censuses(self):
        self.assertEqual([(len(f), sum(f)) for f in FAMILIES],
                         [(100, 100), (100, 100)])

    def test_same_pair_probability(self):
        for families in FAMILIES:
            self.assertEqual(probability(families, 2), 1 / 99)

    def test_different_triple_probability(self):
        self.assertEqual(probability(FAMILIES[0], 3), 0)
        self.assertEqual(probability(FAMILIES[1], 3), 120 / math.comb(100, 3))

    def test_slim_sampling(self):
        model = Path(__file__).with_name("model.slim")
        result = subprocess.check_output(
            [os.getenv("SLIM", "slim"), "-s", "20261217", str(model)], text=True)
        rows = [tuple(map(int, line.split()[1:])) for line in result.splitlines()
                if line.startswith("RESULT ")]
        self.assertEqual([r[:3] for r in rows], [(0, 100, 200000), (1, 100, 200000)])
        for arm, _, n, pair, triple in rows:
            for k, count in ((2, pair), (3, triple)):
                p = probability(FAMILIES[arm], k)
                self.assertLessEqual(abs(count - n * p), 5 * math.sqrt(n * p * (1 - p)))


if __name__ == "__main__":
    unittest.main()
