import json
from pathlib import Path
import unittest
import msprime
import numpy as np
from demo import N, analytic, demo


class TestPairTimeShape(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = demo()

    def test_mean_against_waiting_time_equations(self):
        for row in self.rows:
            target = analytic(N, row["migration"])[row["pair"] == "different"]
            self.assertAlmostEqual(row["mean"], target, delta=0.15)

    def test_median_differs_within_deme(self):
        low, high = self.rows[0], self.rows[2]
        self.assertGreater(low["cdf_at_2000"], 0.6)
        self.assertLess(high["cdf_at_2000"], 0.45)
        self.assertGreater(high["median"] - low["median"], 1200)

    def test_initial_hazard(self):
        for row in self.rows:
            target = 0 if row["pair"] == "different" else 1/(2*N)
            self.assertAlmostEqual(row["initial_rate"], target)

    def test_isolation_special_case(self):
        d = msprime.Demography.island_model([N, N], 0).debug()
        _, same = d.coalescence_rate_trajectory([0, 2000], {0: 2})
        _, different = d.coalescence_rate_trajectory([0, 2000], {0: 1, 1: 1})
        self.assertAlmostEqual(same[-1], np.exp(-1))
        self.assertAlmostEqual(different[-1], 1)
        self.assertAlmostEqual(self.rows[-1]["median"], 2*N*np.log(2), delta=0.05)

    def test_output_replays(self):
        path = Path(__file__).with_name("expected.json")
        self.assertEqual(self.rows, json.loads(path.read_text()))


if __name__ == "__main__":
    unittest.main()
