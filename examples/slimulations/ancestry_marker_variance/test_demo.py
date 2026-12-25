import json
import os
import unittest

from examples.slimulations.ancestry_marker_variance import demo


class TestTwoMarkerAncestry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = demo.run(os.environ.get("SLIM_BIN", "slim"))
        cls.rows = cls.result["rows"]

    def test_exact_distributions(self):
        self.assertEqual(demo.exact_distribution(0), [0.25, 0, 0.5, 0, 0.25])
        self.assertEqual(demo.exact_distribution(0.5), [1/16, 4/16, 6/16, 4/16, 1/16])
        for r in demo.RATES:
            self.assertAlmostEqual(sum(demo.exact_distribution(r)), 1.0)

    def test_exact_variance(self):
        for r in demo.RATES:
            mean, variance, extreme = demo.stats(demo.exact_distribution(r))
            self.assertAlmostEqual(mean, 0.5)
            self.assertAlmostEqual(variance, (1-r)/8)
            self.assertAlmostEqual(extreme, (1-r)**2/2)

    def test_founder_phase_and_margins(self):
        self.assertEqual(self.rows[0]["counts"][1], 0)
        self.assertEqual(self.rows[0]["counts"][3], 0)
        for row in self.rows:
            for p in row["marginal_frequencies"]:
                self.assertLess(abs(p - 0.5), 0.015)

    def test_sample_distribution(self):
        for row in self.rows:
            expected = demo.exact_distribution(row["r"])
            self.assertEqual(sum(row["counts"]), demo.N)
            for count, p in zip(row["counts"], expected, strict=True):
                self.assertLess(abs(count/demo.N - p), 0.015)
            self.assertLess(abs(row["variance"]-row["expected_variance"]), 0.005)

    def test_replay(self):
        self.assertEqual(self.result, json.loads((demo.HERE/"sample_output.json").read_text()))


if __name__ == "__main__":
    unittest.main()
