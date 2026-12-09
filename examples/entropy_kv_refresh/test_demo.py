"""Fixed-input checks and independent full-prefix oracle."""
from itertools import accumulate
from pathlib import Path
import json
import statistics
import unittest

from examples.entropy_kv_refresh.demo import Decoder, TOKENS, dense_read, distribution, run_demo


class Checks(unittest.TestCase):
    def test_entropy_policy_and_threshold_control(self):
        auto, disabled = Decoder(), Decoder()
        a = [auto.advance(x)[2] for x in TOKENS]
        b = [disabled.advance(x, threshold=0.7)[2] for x in TOKENS]
        self.assertEqual(a, [False, False, True])
        self.assertEqual(b, [False, False, False])

    def test_minimum_gap_blocks_an_early_repeat(self):
        model = Decoder()
        flags = [model.advance(0.0, min_gap=3)[2] for _ in range(7)]
        self.assertEqual(flags, [False, False, True, False, False, True, False])

    def test_ablation_scores_on_identical_tokens(self):
        output = run_demo()
        self.assertEqual(output["sparse"]["score"], 0)
        self.assertAlmostEqual(output["dense_stale"]["score"], 1 / 3, places=6)
        self.assertEqual(output["sparse_repaired"]["score"], 1)
        self.assertAlmostEqual(output["dense_repaired"]["score"], 5 / 3, places=6)

    def test_read_only_does_not_repair_cache(self):
        model = Decoder()
        for x in TOKENS:
            model.append_sparse(x)
        before = model.cache.copy()
        dense_read(model.cache)
        self.assertEqual(model.cache, before)
        self.assertEqual(model.clean_prefix, 0)
        model.refresh()
        self.assertEqual(model.cache, [4.0, 1.5, 1.0])

    def test_incremental_repair_matches_independent_full_prefix_oracle(self):
        seq = (*TOKENS, 0.0, 2.0, -2.0)
        model = Decoder()
        for i, token in enumerate(seq, start=1):
            model.append_sparse(token)
            if i in (3, 5, 6):
                score = model.refresh()
                expected_cache = [total / j for j, total in enumerate(accumulate(seq[:i]), 1)]
                self.assertEqual(model.cache, expected_cache)
                self.assertAlmostEqual(score, statistics.fmean(
                    v for j, v in enumerate(expected_cache, 1) for _ in range(j)
                ))

    def test_stable_binary_softmax(self):
        self.assertEqual(distribution(1000), (1.0, 0.0))
        self.assertEqual(distribution(0), (0.5, 0.5))

    def test_expected_json(self):
        golden = Path(__file__).with_name("expected.json").read_text()
        self.assertEqual(json.dumps(run_demo(), sort_keys=True, indent=2) + "\n", golden)


if __name__ == "__main__":
    unittest.main()
