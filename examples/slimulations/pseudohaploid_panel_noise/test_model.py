"""Deterministic replay plus binomial-moment checks."""
import os
import subprocess
import unittest
from pathlib import Path


def simulate(seed):
    root = Path(__file__).resolve().parent
    output = subprocess.check_output(
        [os.environ.get("SLIM", "slim"), "-s", str(seed), str(root / "model.slim")],
        text=True,
    )
    rows = [line for line in output.splitlines() if line.startswith("RESULT ")]
    return "\n".join(rows) + "\n", [
        tuple(map(int, row.split()[1:])) for row in rows
    ]


class PanelsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text, cls.rows = simulate(20261218)

    def test_fixed_diploid_frequency_and_genotypes(self):
        self.assertEqual([(h, a) for h, a, *_ in self.rows],
                         [(0, 100), (50, 100), (100, 100)])

    def test_homozygote_panel_has_no_observation_noise(self):
        h, a, n, total, sumsq = self.rows[0]
        self.assertEqual((total, sumsq), (50*n, 0))

    def test_binomial_moments_on_two_seeds(self):
        for rows in (self.rows, simulate(20261219)[1]):
            for h, a, n, total, sumsq in rows[1:]:
                v = h/4
                # For X ~ Binom(h, 1/2), Var[(X-h/2)^2]=2*v*v-v/2.
                self.assertLess(abs(total/n - 50), 6*(v/n)**.5)
                self.assertLess(abs(sumsq/n - v), 6*((2*v*v-v/2)/n)**.5)

    def test_exact_replay(self):
        expected = Path(__file__).with_name("expected.txt").read_text()
        self.assertEqual(self.text, expected)


if __name__ == "__main__":
    unittest.main()
