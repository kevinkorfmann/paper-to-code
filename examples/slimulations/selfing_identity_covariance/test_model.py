import os
from pathlib import Path
import subprocess
import unittest


class SimulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        here = Path(__file__).resolve().parent
        slim = os.environ.get("SLIM", "slim")
        run = subprocess.run([slim, "-s", "17629", str(here / "model.slim")],
                             capture_output=True, check=True, text=True, timeout=30)
        cls.output = "".join(line + "\n" for line in run.stdout.splitlines()
                             if line.startswith("RESULT "))
        cls.expected = (here / "sample.txt").read_text()
        cls.rows = {row.split()[1]: tuple(map(float, row.split()[2:]))
                    for row in cls.output.splitlines()}

    def test_exact_replay(self):
        self.assertEqual(self.output, self.expected)

    def test_shuffling_preserves_margins(self):
        self.assertEqual(self.rows["shared_class"][:2], self.rows["shuffled_control"][:2])
        for x in self.rows["shared_class"][:2]:
            self.assertAlmostEqual(x, 3 / 8, delta=0.005)

    def test_shared_covariance(self):
        a, b, joint, cov = self.rows["shared_class"]
        self.assertAlmostEqual(joint, 5 / 32, delta=0.005)
        self.assertAlmostEqual(cov, 1 / 64, delta=0.005)
        self.assertAlmostEqual(cov, joint - a * b, delta=0.000002)

    def test_shuffled_covariance_near_zero(self):
        self.assertAlmostEqual(self.rows["shuffled_control"][3], 0, delta=0.005)


if __name__ == "__main__":
    unittest.main()
