import math
import unittest
import numpy as np
from example import fixture, compare, called_pair_diversity


class TestIsolatedSamples(unittest.TestCase):
    def test_variant_missing(self):
        result = compare(fixture())
        self.assertEqual(result["default"], [1, 0, -1])
        self.assertEqual(result["filled"], [1, 0, 0])

    def test_site_diversity(self):
        result = compare(fixture())
        self.assertAlmostEqual(result["site"], 2 / 3)
        self.assertAlmostEqual(result["called"], 1.0)
        self.assertAlmostEqual(result["connected"], 1.0)

    def test_explicit_mutation_is_called(self):
        result = compare(fixture(True))
        self.assertEqual(result["default"], [1, 0, 1])
        self.assertEqual(result["filled"], [1, 0, 1])
        self.assertAlmostEqual(result["site"], result["called"])
        self.assertAlmostEqual(result["site"], 2 / 3)

    def test_no_called_pairs(self):
        self.assertTrue(math.isnan(called_pair_diversity([-1, 0, -1])))

    def test_allele_codes(self):
        self.assertAlmostEqual(called_pair_diversity([0, 2, 2, -1]), 2 / 3)

    def test_by_span(self):
        ts = fixture()
        self.assertAlmostEqual(ts.diversity(), (2 / 3) / 100)


if __name__ == "__main__":
    unittest.main()
