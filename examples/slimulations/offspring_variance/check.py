"""Reproduce the fixture and test it against exact binomial expectations."""
import csv
import io
import math
import pathlib
import subprocess
import unittest

ROOT = pathlib.Path(__file__).resolve().parent
SEED = 20261224
R = 200000


def run():
    output = subprocess.check_output(
        ["slim", "-s", str(SEED), str(ROOT / "model.slim")], text=True,
    )
    return output[output.index("arm\tn_per_type\t"):]


def expectation(n):
    return sum(math.comb(n, k) * 2.0**(-n) * n/(n+2*k)
               for k in range(n+1))


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.output = run()
        cls.rows = list(csv.DictReader(io.StringIO(cls.output), delimiter="\t"))
        cls.by_arm = {(r["arm"], int(r["n_per_type"])): r for r in cls.rows}

    def test_exact_seed_replay(self):
        self.assertEqual(self.output, (ROOT / "expected.tsv").read_text())

    def test_rows(self):
        self.assertEqual(len(self.rows), 6)
        self.assertEqual(set(self.by_arm), {(a, n) for a in
                         ("variable_B", "equal_broods") for n in (2, 10, 100)})
        self.assertTrue(all(int(r["replicates"]) == R for r in self.rows))

    def test_equal_brood_means(self):
        for n in (2, 10, 100):
            row = self.by_arm["variable_B", n]
            self.assertEqual(float(row["mean_A_brood"]), 2)
            # Sample mean across R*n independent B parents; SD of 0/4 is 2.
            self.assertLess(abs(float(row["mean_B_brood"]) - 2),
                            6*2/math.sqrt(R*n))

    def test_exact_expectation(self):
        self.assertAlmostEqual(expectation(2), 7/12)
        for n in (2, 10, 100):
            row = self.by_arm["variable_B", n]
            p, se = float(row["mean_A_fraction"]), float(row["MC_SE"])
            self.assertLess(abs(p - expectation(n)), 6*se)
            self.assertGreater(p, 0.5)

    def test_size_dependence(self):
        values = [float(self.by_arm["variable_B", n]["mean_A_fraction"])
                  for n in (2, 10, 100)]
        self.assertGreater(values[0], values[1])
        self.assertGreater(values[1], values[2])

    def test_equal_brood_control(self):
        for n in (2, 10, 100):
            row = self.by_arm["equal_broods", n]
            self.assertEqual(float(row["mean_A_fraction"]), 0.5)
            self.assertEqual(float(row["mean_B_brood"]), 2)
            self.assertEqual(float(row["MC_SE"]), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
