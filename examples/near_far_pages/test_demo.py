import json
import unittest
from pathlib import Path

from demo import PROTECTED, QUERY, REGIONS, dot, page_score, run, select


class TestPages(unittest.TestCase):
    def test_signed_extrema_bound_every_token(self):
        keys = [(8, -5), (-5, 8)]
        for q in [(1, 1), (-2, 1), (0, -3), (0, 0)]:
            self.assertGreaterEqual(page_score(q, keys, "minmax"),
                                    max(dot(q, key) for key in keys))
        self.assertEqual(page_score((1, -2), keys, "minmax"), 18)

    def test_extrema_can_combine_incompatible_keys(self):
        keys = [(8, -5), (-5, 8)]
        self.assertEqual(page_score(QUERY, keys, "minmax"), 16)
        self.assertEqual(max(dot(QUERY, k) for k in keys), 3)

    def test_rank_with_equal_budgets(self):
        results = run()
        self.assertEqual(results["regional"]["tokens"], [0, 1, 5])
        self.assertEqual(results["all_mean"]["tokens"], [0, 5, 6])
        self.assertEqual(results["all_minmax"]["tokens"], [0, 1, 7])
        regional_mass = results["regional"]["original_dense_mass"]
        self.assertTrue(all(regional_mass > results[m]["original_dense_mass"]
                            for m in ("all_mean", "all_minmax")))

    def test_protected_tokens_count_against_budget(self):
        modes = {"near": "mean", "far": "minmax"}
        budgets = {"near": 1, "far": 1}
        self.assertEqual(select(QUERY, REGIONS, modes, budgets, PROTECTED, 1)[1], [0])
        with self.assertRaises(ValueError):
            select(QUERY, REGIONS, modes, budgets, PROTECTED, 0)

    def test_replay(self):
        self.assertEqual(run(), json.loads(Path(__file__).with_name(
            "sample_output.json").read_text()))


if __name__ == "__main__":
    unittest.main()
