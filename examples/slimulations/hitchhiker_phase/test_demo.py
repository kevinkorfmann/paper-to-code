import json
import os
from pathlib import Path
import unittest

from demo import run, theory


class TestHitchhiking(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = run(os.environ.get("SLIM", "slim"))
        cls.by_arm = {r["arm"]: r for r in cls.rows}

    def test_analytical_values(self):
        for arm, target in [(True, 19/30), (False, 11/30)]:
            x = theory(arm, 0.1, 1)
            self.assertAlmostEqual(x["A"], target)
            self.assertAlmostEqual(x["B"], 2/3)
            self.assertAlmostEqual(x["survival"], 9/16)

    def test_same_zygote_marginals(self):
        for row in self.rows:
            for locus in "AB":
                self.assertAlmostEqual(row[f"zygote_{locus}"], 0.5, delta=0.012)

    def test_survivors_match_theory(self):
        for row in self.rows:
            for locus in "AB":
                self.assertAlmostEqual(row[f"survivor_{locus}"],
                                       row["expected"][locus], delta=0.015)
            self.assertAlmostEqual(row["kept"]/row["n"],
                                   row["expected"]["survival"], delta=0.015)

    def test_phase_reverses_neutral_response(self):
        self.assertGreater(self.by_arm["coupled"]["survivor_A"], 0.6)
        self.assertLess(self.by_arm["repulsion"]["survivor_A"], 0.4)
        self.assertAlmostEqual(self.by_arm["unlinked"]["survivor_A"], 0.5,
                               delta=0.012)
        self.assertEqual(self.by_arm["neutral"]["survivor_A"],
                         self.by_arm["neutral"]["zygote_A"])

    def test_exact_replay(self):
        expected = json.loads(Path(__file__).with_name("expected.json").read_text())
        self.assertEqual(self.rows, expected)


if __name__ == "__main__":
    unittest.main()
