import unittest
from demo import spans, trees


class ContinuityTests(unittest.TestCase):
    def test_redundant_boundary(self):
        tables, pair = trees()
        self.assertEqual(spans(tables, pair), [(0, 10, 4), (10, 20, 4)])
        self.assertEqual(spans(tables, pair, 15), [])

    def test_squash_recovers_long_tract(self):
        tables, pair = trees()
        tables.edges.squash()
        self.assertEqual(spans(tables, pair, 15), [(0, 20, 4)])

    def test_distinct_paths_survive_squash(self):
        tables, pair = trees(True)
        tables.edges.squash()
        self.assertEqual(spans(tables, pair), [(0, 10, 4), (10, 20, 4)])
        self.assertEqual(spans(tables, pair, 15), [])

    def test_mrca_and_branch_distances_are_identical(self):
        values = []
        for change in (False, True):
            tables, pair = trees(change)
            ts = tables.tree_sequence()
            values.append((ts.at(5).mrca(*pair), ts.at(15).mrca(*pair),
                           ts.diversity(mode="branch")))
        self.assertEqual(values, [(4, 4, 4.0)]*2)
