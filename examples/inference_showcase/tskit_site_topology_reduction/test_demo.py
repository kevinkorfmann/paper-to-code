import unittest

from examples.inference_showcase.tskit_site_topology_reduction.demo import fixture, intervals


class SiteTopologyTests(unittest.TestCase):
    def setUp(self):
        self.full = fixture()
        self.default = self.full.simplify()
        self.reduced = self.full.simplify(reduce_to_site_topology=True)

    def test_snp_calls(self):
        self.assertEqual(self.full.genotype_matrix().tolist(), [[1, 0], [1, 0]])
        self.assertEqual(self.full.genotype_matrix().tolist(),
                         self.reduced.genotype_matrix().tolist())
        self.assertAlmostEqual(self.reduced.diversity(mode="site"), 2 / 30)

    def test_same_tree_at_each_snp(self):
        for position, age in [(5, 1), (25, 3)]:
            for ts in (self.full, self.reduced):
                tree = ts.at(position)
                self.assertEqual(tree.tmrca(*ts.samples()), age)

    def test_breakpoints(self):
        self.assertEqual(intervals(self.default), [(0, 10, 1), (10, 20, 9), (20, 30, 3)])
        self.assertEqual(intervals(self.reduced), [(0, 25, 1), (25, 30, 3)])

    def test_branch_diversity(self):
        self.assertAlmostEqual(self.default.diversity(mode="branch"), 26 / 3)
        self.assertAlmostEqual(self.reduced.diversity(mode="branch"), 8 / 3)
