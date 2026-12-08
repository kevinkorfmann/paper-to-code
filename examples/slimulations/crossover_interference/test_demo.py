import math
import unittest

from .demo import N, TREATMENTS, parse, simulate, theory


class InterferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.measured = simulate()

    def test_exact_marginals_and_outer_fraction(self):
        for double, outer in ((0.04, 0.32), (0.0, 0.40)):
            p = theory(double)
            self.assertAlmostEqual(sum(p), 1.0)
            self.assertAlmostEqual(p[1] + p[3], 0.2)
            self.assertAlmostEqual(p[2] + p[3], 0.2)
            self.assertAlmostEqual(p[1] + p[2], outer)

    def test_marker_counts_agree_with_theory(self):
        gametes = 2 * N
        for name, double, _ in TREATMENTS:
            for n, p in zip(self.measured[name]["state_counts"], theory(double)):
                if p == 0:
                    self.assertEqual(n, 0)
                else:
                    self.assertLess(abs(n - gametes*p), 6 * math.sqrt(gametes*p*(1-p)))

    def test_rejects_marker_callback_mismatch_and_wrong_endpoint(self):
        valid = "COUNTS,6,2,2,0,6,2,2,0,4\n"
        self.assertEqual(parse(valid, 10), (6, 2, 2, 0))
        for bad in ("COUNTS,6,2,2,0,5,3,2,0,4\n",
                    "COUNTS,6,2,2,0,6,2,2,0,5\n", valid + valid):
            with self.assertRaises(ValueError):
                parse(bad, 10)
