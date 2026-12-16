import unittest

from examples.sas_gate_position.demo import attention


class GateTests(unittest.TestCase):
    def test_current_mass(self):
        blocks = [[(0, 0)], [(0, 0)], [(0, 1)]]
        self.assertAlmostEqual(attention(blocks, [0, 0]), 0.5)
        self.assertAlmostEqual(attention(blocks, [0, 0], inner=False), 1 / 3)

    def test_shift_invariance(self):
        blocks = [[(1, 4)], [(0, -1), (2, 3)], [(0, 2)]]
        for inner in (True, False):
            self.assertAlmostEqual(attention(blocks, [0, 2], inner=inner),
                                   attention(blocks, [1000, 1002], inner=inner))

    def test_equal_values(self):
        blocks = [[(0, 1)], [(0, 1)], [(0, 1)]]
        self.assertAlmostEqual(attention(blocks, [0, 0]), 1)
        self.assertAlmostEqual(attention(blocks, [0, 0], inner=False), 2 / 3)

    def test_current_only(self):
        for inner in (True, False):
            self.assertAlmostEqual(attention([[(0, 1), (0, 3)]], [], inner=inner), 2)

    def test_invalid_blocks(self):
        for blocks, scores in [([], []), ([[], [(0, 1)]], [0]),
                               ([[(0, 1)]], [0])]:
            with self.assertRaises(ValueError):
                attention(blocks, scores)
