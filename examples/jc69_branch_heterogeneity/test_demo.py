import unittest

from demo import build, jc69, simulate


class DemoTest(unittest.TestCase):
    def test_branch_distances(self):
        tree = build([0.25, 1.75], 10)
        self.assertEqual(list(tree.diversity(windows=[0, 10, 20], mode="branch")),
                         [0.5, 3.5])
        self.assertEqual(tree.diversity(mode="branch"), 2)

    def test_low_rate_limit(self):
        self.assertAlmostEqual(jc69(1, 1e-7) / 2e-7, 1, places=6)

    def test_saturation(self):
        self.assertEqual(jc69(100, 1), 0.75)

    def test_heterogeneity_reduces_expected_diversity(self):
        self.assertLess((jc69(0.25, .5) + jc69(1.75, .5)) / 2, jc69(1, .5))

    def test_seeded_overlay_matches_theory(self):
        for times, seed in [([1, 1], 71027), ([0.25, 1.75], 71028)]:
            result = simulate(times, 50000, .5, seed)
            self.assertLess(abs(result["site_diversity_simulated"] -
                                result["site_diversity_expected"]), .007)


if __name__ == "__main__":
    unittest.main()
