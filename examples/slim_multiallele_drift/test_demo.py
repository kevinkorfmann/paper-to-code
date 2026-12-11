import os
import unittest

from demo import independent_binomial_invalid, run, summarize


class DemoTest(unittest.TestCase):
    def test_impossible_binomial_outcomes(self):
        self.assertAlmostEqual(independent_binomial_invalid(1, .5), .25)

    def test_negative_count_rejected(self):
        with self.assertRaises(ValueError):
            summarize([(27, 20, -7), (18, 18, 4)])

    def test_covariance_analytic(self):
        result = summarize([(20, 10, 10), (10, 20, 10)])
        self.assertAlmostEqual(result["observed_covariance_a_b"], -.03125)

    def test_slim_seeded_against_multinomial(self):
        result = run(os.environ.get("SLIM", "slim"))
        for observed, expected in zip(result["mean_frequencies"], [.45,.45,.10]):
            self.assertLess(abs(observed-expected), .007)
        self.assertEqual(result["observed_invalid_rows"], 0)
        self.assertLess(abs(result["observed_covariance_a_b"] -
                            result["expected_wright_fisher_covariance_a_b"]), .001)


if __name__ == "__main__":
    unittest.main()
