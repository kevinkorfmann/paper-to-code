import json
import math
import subprocess
import sys
import unittest

from demo import COPIES, HERE, REPS, expected


class DominanceTests(unittest.TestCase):
    def test_formula_matches_independent_delta(self):
        for p in (0.1, 0.9):
            for h in (0.0, 0.5, 1.0):
                s = 0.2
                mean_w = 1 + s * (p**2 + 2 * h * p * (1 - p))
                delta = s * p * (1 - p) * (h + (1 - 2 * h) * p) / mean_w
                self.assertAlmostEqual(expected(p, h, s) - p, delta)

    def test_neutral_selection_and_boundaries(self):
        for p in (0.0, 0.1, 0.9, 1.0):
            self.assertAlmostEqual(expected(p, 0.5, 0.0), p)
        for p in (0.0, 1.0):
            self.assertAlmostEqual(expected(p, 0.5, 0.2), p)

    def test_order_reverses(self):
        self.assertLess(expected(0.1, 0.0, 0.2), expected(0.1, 1.0, 0.2))
        self.assertGreater(expected(0.9, 0.0, 0.2), expected(0.9, 1.0, 0.2))

    def test_simulation_and_replay(self):
        output = subprocess.check_output([sys.executable, HERE / "demo.py"], text=True)
        self.assertEqual(output, (HERE / "sample_output.json").read_text())
        result = json.loads(output)
        self.assertEqual(len(result["rows"]), 8)
        for row in result["rows"]:
            p_next = row["p"] + row["expected_delta"]
            theoretical_se = math.sqrt(p_next * (1 - p_next) / (COPIES * REPS))
            self.assertLess(abs(row["observed_delta"] - row["expected_delta"]),
                            4 * theoretical_se)
            self.assertAlmostEqual(row["mc_se"] / theoretical_se, 1, delta=0.15)


if __name__ == "__main__":
    unittest.main()
