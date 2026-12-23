"""Reproducibility checks for the SLiM parent-copy experiment."""
import csv
import io
import math
import os
from pathlib import Path
import subprocess
import unittest

HERE = Path(__file__).resolve().parent
SLIM = os.environ.get("SLIM_BIN", "slim")


def run():
    output = subprocess.check_output(
        [SLIM, "-s", "20261223", str(HERE / "sex_ratio.slim")], text=True
    )
    return "females\t" + output.split("females\t", 1)[1]


class SexRatioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.output = run()
        cls.rows = list(csv.DictReader(io.StringIO(cls.output), delimiter="\t"))
        cls.counts = [int(row["shared_parental_copy"]) for row in cls.rows]

    def test_same_census(self):
        self.assertEqual([(int(r["females"]), int(r["males"])) for r in self.rows],
                         [(50, 50), (95, 5), (5, 95)])
        self.assertTrue(all(int(r["trials"]) == 1_000_000 for r in self.rows))

    def test_binomial_expectation(self):
        for row, count in zip(self.rows, self.counts):
            nf, nm, n = (int(row[k]) for k in ("females", "males", "trials"))
            p = 1/(8*nf) + 1/(8*nm)
            self.assertLess(abs(count - n*p), 5*math.sqrt(n*p*(1-p)))

    def test_skew_increases_collisions(self):
        self.assertTrue(all(count > 5*self.counts[0] for count in self.counts[1:]))

    def test_sex_symmetry(self):
        self.assertLess(abs(self.counts[1] - self.counts[2]), 1000)

    def test_exact_replay(self):
        self.assertEqual(run(), self.output)
        self.assertEqual((HERE / "expected.tsv").read_text(), self.output)


if __name__ == "__main__":
    unittest.main()
