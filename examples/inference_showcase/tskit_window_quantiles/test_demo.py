import unittest
from demo import build, summarize

class TestDemo(unittest.TestCase):
    def test_exact_span_counts(self):
        for inputs, expected in [((90, 40), [[90, 10], [40, 60]]),
                                 ((60, 10), [[60, 40], [10, 90]])]:
            self.assertEqual(summarize(inputs)[0].tolist(), expected)

    def test_window_medians_match(self):
        self.assertEqual(summarize((90, 40))[1].tolist(), [10, 100])
        self.assertEqual(summarize((60, 10))[1].tolist(), [10, 100])

    def test_pooled_medians_differ(self):
        self.assertEqual(summarize((90, 40))[2], 10)
        self.assertEqual(summarize((60, 10))[2], 100)

    def test_permutation(self):
        self.assertEqual(summarize((40, 90))[1].tolist(), [100, 10])
        self.assertEqual(summarize((40, 90))[2], 10)

    def test_fixture_has_one_pair_no_sites_and_no_gaps(self):
        ts = build((90, 40))
        self.assertEqual(ts.num_samples, 2)
        self.assertEqual(ts.num_sites, 0)
        self.assertEqual(sum(tree.span for tree in ts.trees() if tree.num_roots == 1), 200)
