"""Algebra, routing edge cases, causality and output replay."""
from itertools import product
from pathlib import Path
import subprocess
import sys
import unittest

from demo import FIXTURE, Token, dense, streamed


class ArkReadoutTests(unittest.TestCase):
    def test_all_route_masks_match_direct_causal_sum(self):
        for mask in product((False, True), repeat=len(FIXTURE)):
            tokens = [Token(x.q, x.k, x.v, route, x.decay)
                      for x, route in zip(FIXTURE, mask)]
            rows = streamed(tokens)
            for i, (row, value) in enumerate(zip(rows, dense(tokens))):
                self.assertAlmostEqual(row["joint_output"], value, places=12)
                self.assertEqual(row["cached_keys"], sum(mask[:i + 1]))

    def test_single_denominator_not_equal_branch_average(self):
        row = streamed(FIXTURE)[1]
        self.assertEqual(row["exponential_mass"], 0.25)
        self.assertEqual(row["linear_mass"], 1.0)
        self.assertEqual(row["joint_output"], 2.0)
        self.assertEqual(row["equal_branch_output"], 5.0)

    def test_future_cannot_change_prefix(self):
        self.assertEqual(streamed(FIXTURE[:2]), streamed(FIXTURE)[:2])

    def test_full_decay_reset(self):
        tokens = [FIXTURE[0], FIXTURE[1], Token(1, 0, 9, False, 0)]
        self.assertEqual(streamed(tokens)[-1]["joint_output"], 9)

    def test_constant_values_are_preserved(self):
        tokens = [Token(x.q, x.k, 7, x.retain, x.decay) for x in FIXTURE]
        for row in streamed(tokens):
            self.assertAlmostEqual(row["joint_output"], 7)

    def test_sample_replay(self):
        here = Path(__file__).resolve().parent
        out = subprocess.check_output([sys.executable, str(here / "demo.py")])
        self.assertEqual(out, (here / "sample_output.json").read_bytes())
