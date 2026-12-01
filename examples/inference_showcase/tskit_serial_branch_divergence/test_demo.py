import unittest

import demo


class SerialSampleTests(unittest.TestCase):
    def test_exact_conditional_distances(self):
        rows = demo.results()
        self.assertEqual(rows["0"]["window_branch_divergence"], [200, 600])
        self.assertEqual(rows["80"]["window_branch_divergence"], [120, 520])

    def test_branch_distances_match_tree_paths(self):
        for age in (0, 80):
            ts = demo.make_sequence(age)
            self.assertEqual(demo.summarize(ts)["window_branch_divergence"],
                             [tree.distance_between(0, 1) for tree in ts.trees()])

    def test_span_weighted_time_not_unweighted(self):
        for age in (0, 80):
            ts = demo.make_sequence(age)
            truth = sum(tree.span * tree.tmrca(0, 1) for tree in ts.trees()) / ts.sequence_length
            self.assertEqual(truth, 250)
            self.assertEqual(demo.summarize(ts)["span_mean_tmrca"], truth)

    def test_raw_divergence_changes(self):
        rows = demo.results()
        self.assertEqual(rows["0"]["span_mean_branch_divergence"], 500)
        self.assertEqual(rows["80"]["span_mean_branch_divergence"], 420)
