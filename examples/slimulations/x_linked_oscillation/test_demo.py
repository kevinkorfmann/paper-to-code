"""Check seeded simulation under the independent transmission recurrence."""
import os
import unittest

from examples.slimulations.x_linked_oscillation.demo import HERE, N, REPS, render, summary


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = summary(os.getenv("SLIM_BIN", "slim"))
        cls.x = cls.result["arms"]["X"]
        cls.a = cls.result["arms"]["A"]

    def test_correct_number_of_X_copies(self):
        for row in self.x:
            self.assertEqual(row["female_marked_total"][1], N * REPS)
            self.assertEqual(row["male_marked_total"][1], N * REPS // 2)
        for row in self.a:
            self.assertEqual(row["female_marked_total"][1], N * REPS)
            self.assertEqual(row["male_marked_total"][1], N * REPS)

    def test_first_X_generation_is_deterministic(self):
        observed = [(r["female_observed"], r["male_observed"]) for r in self.x[:2]]
        self.assertEqual(observed, [(1., 0.), (0.5, 1.)])

    def test_X_difference_changes_sign_and_halves_in_expectation(self):
        for t, row in enumerate(self.x):
            gap = row["female_observed"] - row["male_observed"]
            self.assertGreater(gap * (-1) ** t, 0)
            self.assertLess(abs(gap - (-0.5) ** t), .02)
            self.assertLess(abs(row["pooled_observed"] - 2/3), .01)

    def test_autosomal_control_loses_sex_gap_after_one_generation(self):
        self.assertEqual(self.a[0]["female_observed"], 1.)
        self.assertEqual(self.a[0]["male_observed"], 0.)
        for row in self.a[1:]:
            self.assertLess(abs(row["female_observed"] - .5), .015)
            self.assertLess(abs(row["male_observed"] - .5), .015)

    def test_exact_seeded_replay(self):
        self.assertEqual(render(self.result), (HERE / "expected.json").read_text())


if __name__ == "__main__":
    unittest.main()
