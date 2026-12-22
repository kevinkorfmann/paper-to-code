import math
import unittest

from model import State, continuation_error, fixture, peak_mass_equal_output, state, suffix


class AppendTest(unittest.TestCase):
    def setUp(self):
        self.a, self.b = fixture()

    def test_static_outputs_match(self):
        self.assertAlmostEqual(self.a.output, 0.5)
        self.assertAlmostEqual(self.b.output, 0.5)
        self.assertAlmostEqual(self.a.mass, 4)
        self.assertAlmostEqual(self.b.mass, 16)

    def test_shared_suffix_matches_dense(self):
        for historical, logit in ((self.a, math.log(2)), (self.b, math.log(8))):
            dense = state([logit, logit, math.log(8)], [0, 1, -1])
            self.assertAlmostEqual(historical.append(suffix(8, -1)).output, dense.output)

    def test_append_error(self):
        self.assertAlmostEqual(self.a.append(suffix(8, -1)).output, -0.5)
        self.assertAlmostEqual(self.b.append(suffix(8, -1)).output, 0)
        self.assertAlmostEqual(continuation_error(self.a, self.b, 8, -1), 0.5)

    def test_analytic_peak_on_grid(self):
        peak = peak_mass_equal_output(self.a, self.b)
        self.assertAlmostEqual(peak, 8)
        error = continuation_error(self.a, self.b, peak, -1)
        for k in range(-100, 101):
            s = peak * math.exp(k / 10)
            self.assertLessEqual(continuation_error(self.a, self.b, s, -1), error + 1e-12)

    def test_mass_correction_preserves_every_fixture_suffix(self):
        corrected = State(self.b.output * self.a.mass, self.a.mass)
        for s in (0, 0.1, 1, 8, 64, 1e6):
            for value in (-1, 0, 0.5, 1):
                self.assertAlmostEqual(continuation_error(self.a, corrected, s, value), 0)

    def test_equal_suffix_value_masks_mass_error(self):
        for s in (0, 1, 8, 64):
            self.assertAlmostEqual(continuation_error(self.a, self.b, s, 0.5), 0)


if __name__ == "__main__":
    unittest.main()
