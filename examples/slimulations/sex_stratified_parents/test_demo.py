import os
import unittest

from .demo import expected, run, summary


class ParentalPoolsTest(unittest.TestCase):
    def test_equal_census_not_equal_gamete_average(self):
        for f, m, p, h in ((45, 5, .25, .375), (36, 14, .45, .62)):
            theory = expected(f, m)
            self.assertEqual(theory["parental_census_frequency"], .25)
            self.assertAlmostEqual(theory["offspring_frequency"], p)
            self.assertAlmostEqual(theory["offspring_heterozygosity"], h)

    def test_simulation_matches_finite_sampling_expectation(self):
        panels = summary(os.environ.get("SLIM_BIN", "slim"))["panels"]
        for name, p, h in (("same_frequency", .25, .375),
                            ("different_frequencies", .45, .62)):
            self.assertAlmostEqual(panels[name]["offspring_frequency"], p, delta=.005)
            self.assertAlmostEqual(panels[name]["offspring_heterozygosity"], h, delta=.007)

    def test_opposite_fixed_parent_pools_make_all_heterozygotes(self):
        slim = os.environ.get("SLIM_BIN", "slim")
        self.assertEqual(run(slim, 0, 20, 2026120703, reps=8), [(100, 100)] * 8)
        self.assertEqual(run(slim, 180, 0, 2026120704, reps=8), [(100, 100)] * 8)
