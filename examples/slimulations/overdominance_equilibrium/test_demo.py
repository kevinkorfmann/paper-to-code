import json
import os
from pathlib import Path
import unittest

from demo import REPS, expected_p, run


class TestOverdominance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = run(os.environ.get("SLIM_BIN", "slim"))

    def test_equilibrium_formula(self):
        self.assertAlmostEqual(expected_p(0.4), 0.4)
        self.assertEqual((expected_p(0), expected_p(1)), (0, 1))

    def test_motion_is_toward_equilibrium(self):
        low, _, high = self.result["rows"]
        self.assertGreater(low["mean_change"], 0)
        self.assertLess(high["mean_change"], 0)

    def test_agrees_with_deterministic_recursion_in_mean(self):
        self.assertEqual(self.result["replicates_per_start"], REPS)
        for row in self.result["rows"]:
            self.assertLess(abs(row["mean_change"] - row["expected_change"]),
                            4 * row["monte_carlo_se"])

    def test_replay(self):
        self.assertEqual(self.result, json.loads(Path(__file__).with_name(
            "sample_output.json").read_text()))


if __name__ == "__main__":
    unittest.main()
