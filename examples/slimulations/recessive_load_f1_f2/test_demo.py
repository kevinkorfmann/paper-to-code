from pathlib import Path
import unittest
from demo import run


class RecessiveMasking(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lines = run()
        cls.rows = {x[0]: ([int(v) for v in x[1:5]], float(x[5]))
                    for x in (line.split(",") for line in cls.lines)}

    def test_founders_and_f1(self):
        self.assertEqual(self.rows["founders"], ([2, 1, 1, 0], 0.8))
        self.assertEqual(self.rows["F1"], ([20000, 0, 0, 0], 1.0))

    def test_f2_mendelian_margins_and_joint(self):
        (n, left, right, both), _ = self.rows["F2"]
        for observed, expected in [(left, 0.25), (right, 0.25), (both, 0.0625)]:
            self.assertAlmostEqual(observed/n, expected, delta=0.01)

    def test_f2_fitness(self):
        (n, left, right, both), observed = self.rows["F2"]
        self.assertAlmostEqual(observed, 1 - 0.2*(left+right)/n + 0.04*both/n, places=6)
        self.assertAlmostEqual(observed, 0.95**2, delta=0.003)

    def test_seeded_replay(self):
        self.assertEqual(self.lines, Path(__file__).with_name("output.csv").read_text().splitlines()[1:])
