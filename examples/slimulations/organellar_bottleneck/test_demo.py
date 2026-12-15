from pathlib import Path
import unittest
from demo import run


class BottleneckTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lines = run()
        cls.rows = {int(x[0]): (int(x[1]), int(x[2]), float(x[3]), float(x[4]))
                    for x in (line.split(",") for line in cls.lines)}

    def test_mean_preserved(self):
        for reps, _, mean, _ in self.rows.values():
            self.assertEqual(reps, 2048)
            self.assertAlmostEqual(mean, 0.1, delta=0.01)

    def test_binomial_variance(self):
        for n, (_, _, _, var) in self.rows.items():
            self.assertAlmostEqual(var / (0.09/n), 1, delta=0.15)

    def test_neutral_loss(self):
        for n, (reps, lost, _, _) in self.rows.items():
            self.assertAlmostEqual(lost/reps, 0.9**n, delta=0.04 if n == 10 else 0.002)

    def test_exact_replay(self):
        self.assertEqual(self.lines, Path(__file__).with_name("output.csv").read_text().splitlines()[1:])
