import unittest
from demo import afs, trees


class TestSubsetBoundary(unittest.TestCase):
    def setUp(self):
        self.ts, self.a, self.b = trees()

    def test_synthetic_genotypes(self):
        self.assertEqual(self.ts.genotype_matrix().tolist(),
                         [[1, 1, 1, 0, 0, 0], [0, 0, 0, 1, 0, 0], [1]*6])

    def test_subset_boundary(self):
        self.assertEqual(afs(self.ts, [self.a]).tolist(), [1, 0, 0, 1])

    def test_simplifying(self):
        a_only = self.ts.simplify(self.a)
        self.assertEqual(afs(a_only, [a_only.samples()]).tolist(), [0]*4)

    def test_joint(self):
        joint = afs(self.ts, [self.a, self.b])
        self.assertEqual((joint[3, 0], joint[0, 1], joint[3, 3], joint.sum()), (1, 1, 0, 2))
