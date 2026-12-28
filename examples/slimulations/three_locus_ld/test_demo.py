import json
from pathlib import Path
import unittest

from .demo import exact, stats, simulate, PANELS, MODES


class ThreeLocusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = simulate()
        cls.arms = cls.result["arms"]

    def test_exact_marginals_and_pairs(self):
        for panel in PANELS:
            for mode in MODES:
                summary = stats(exact(panel, mode))
                self.assertEqual(summary["allele_frequencies"], [0.5]*3)
                self.assertEqual(summary["pairwise_D"], [0.0]*3)

    def test_exact_parity_and_third_order(self):
        self.assertEqual(exact("even", "linked"), [.25,0,0,.25,0,.25,.25,0])
        self.assertEqual(exact("even", "independent"),
                         [5/32,3/32,3/32,5/32,3/32,5/32,5/32,3/32])
        for mode, expected in (("linked", -1/8), ("independent", -1/32)):
            self.assertEqual(stats(exact("even",mode))["third_central_moment"], expected)

    def test_full_controls(self):
        for mode in MODES:
            self.assertEqual(exact("full",mode), [1/8]*8)
            self.assertEqual(stats(exact("full",mode))["third_central_moment"], 0)

    def test_simulation_matches_frequencies(self):
        for key, arm in self.arms.items():
            n = self.result["n_per_arm"]
            self.assertEqual(sum(arm["counts"]), n)
            for value, expected in zip(arm["counts"], exact(*key.split("_"))):
                self.assertLessEqual(abs(value/n - expected), .008)
            for x in arm["observed"]["pairwise_D"]:
                self.assertLess(abs(x), .004)
            self.assertLess(abs(arm["observed"]["even_frequency"] -
                                arm["exact"]["even_frequency"]), .008)

    def test_linked_even_parity_has_no_odd_gametes(self):
        self.assertEqual([self.arms["even_linked"]["counts"][i] for i in (1,2,4,7)], [0]*4)

    def test_saved_output_and_replay(self):
        with (Path(__file__).parent / "sample_summary.json").open() as handle:
            self.assertEqual(self.result, json.load(handle))
        self.assertEqual(self.result, simulate())
