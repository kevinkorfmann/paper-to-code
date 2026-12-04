import json
import os
from pathlib import Path
import unittest
from demo import run, simulate

SLIM = os.environ.get("SLIM_BIN", "slim")


class TestReciprocalSwap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = run(SLIM)

    def test_population_total_and_covariance(self):
        self.assertEqual(self.result["pooled_counts"], [200])
        self.assertEqual(self.result["correlation"], -1.0)

    def test_close_to_hypergeometric_expectations(self):
        for observed, expected in zip(self.result["means"], (0.32, 0.68), strict=True):
            self.assertAlmostEqual(observed, expected, delta=0.003)
        self.assertAlmostEqual(
            self.result["variance_a"], self.result["expected_variance_a"], delta=0.00006)

    def test_no_swap_control(self):
        self.assertEqual(set(simulate(SLIM, 0)), {(40, 160)})

    def test_replay(self):
        self.assertEqual(self.result, json.loads(Path(__file__).with_name(
            "sample_output.json").read_text()))


if __name__ == "__main__":
    unittest.main()
