from itertools import product
from pathlib import Path
import subprocess
import sys
import unittest

from examples.premix_restore_cost.demo import Plan, choose


class RestorePlanning(unittest.TestCase):
    def test_cost_beats_depth(self):
        self.assertEqual(choose([0, 0, 4, 4], {2: 0, 4: 6}, [12, 9, 6, 3, 0]),
                         Plan(2, 0, 6))

    def test_warm_deep_checkpoint(self):
        self.assertEqual(choose([0]*4, {2: 0, 4: 0}, [12, 9, 6, 3, 0]), Plan(4, 0, 0))

    def test_missing_early_key_invalidates_deeper_state(self):
        self.assertEqual(choose([0, None, 0, 0], {2: 0, 4: 0}, [12, 9, 6, 3, 0]),
                         Plan(0, 0, 12))

    def test_tie_keeps_shallower_point(self):
        self.assertEqual(choose([0]*4, {2: 0, 4: 6}, [12, 9, 6, 3, 0]), Plan(2, 0, 6))

    def test_matches_independent_candidate_enumeration(self):
        replay = [12, 9, 6, 3, 0]
        for loads in product([None, 0, 4], repeat=4):
            for state in [{}, {2: 0}, {4: 0}, {2: 0, 4: 6}]:
                allowed = {0: 12}
                for p in state:
                    if None not in loads[:p]:
                        allowed[p] = sum(loads[:p]) + state[p] + replay[p]
                want = min(allowed, key=lambda p: (allowed[p], p))
                plan = choose(loads, state, replay)
                self.assertEqual((plan.position, plan.total), (want, allowed[want]))

    def test_cli_matches_committed_sample(self):
        root = Path(__file__).resolve().parents[2]
        out = subprocess.check_output([sys.executable, "-m", "examples.premix_restore_cost.demo"], cwd=root)
        self.assertEqual(out, Path(__file__).with_name("output.txt").read_bytes())
