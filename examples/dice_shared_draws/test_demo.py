from pathlib import Path
import math
import subprocess
import sys
import unittest

from examples.dice_shared_draws.demo import DRAFT, TARGET, DRAWS, draws, evaluate, winner


class SharedDrawTests(unittest.TestCase):
    def test_draw_changes_the_prioritized_candidate(self):
        self.assertEqual(winner(DRAFT, (0, 0, 0)), 0)
        self.assertEqual(winner(DRAFT, (0, 1, 0)), winner(TARGET, (0, 1, 0)))
        self.assertEqual(winner(TARGET, (0, 1, 0)), 1)

    def test_sharing_does_not_guarantee_a_hit(self):
        noise = (0, 0.45, 0)
        self.assertNotEqual(winner(TARGET, noise), winner(DRAFT, noise))

    def test_target_matches_softmax(self):
        _, freq = evaluate()
        weights = [math.exp(v) for v in TARGET]
        for i, w in enumerate(weights):
            self.assertAlmostEqual(freq[i]/DRAWS, w/sum(weights), delta=0.018)

    def test_shared_draws_improve_hits_in_this_fixture(self):
        hit, _ = evaluate()
        self.assertGreater(hit["shared draws"], hit["logits only"])
        self.assertGreater(hit["shared draws"], hit["independent draws"])
        self.assertEqual(list(draws(3, 5)), list(draws(3, 5)))

    def test_cli_matches_committed_sample(self):
        root = Path(__file__).resolve().parents[2]
        out = subprocess.check_output([sys.executable, "-m", "examples.dice_shared_draws.demo"], cwd=root)
        self.assertEqual(out, Path(__file__).with_name("output.txt").read_bytes())
