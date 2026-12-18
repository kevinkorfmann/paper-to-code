import unittest
from demo import QUERIES, KEYS, VALUES, BIAS, attention, dot, fit_direction, fold


class FoldTest(unittest.TestCase):
    def setUp(self):
        self.u = fit_direction(QUERIES)
        self.keys = fold(KEYS, BIAS, self.u)

    def test_normalizes_mean_on_nondiagonal_context(self):
        qs = [(2., -1.), (1., 3.), (4., 0.)]
        u = fit_direction(qs)
        self.assertAlmostEqual(sum(dot(q, u) for q in qs)/3, 1)
        self.assertNotEqual(u[1], 0)

    def test_exact_on_plane_with_nonzero_keys(self):
        keys = [(1., 2.), (3., -1.)]
        q = (1., 4.)
        self.assertAlmostEqual(attention(q, fold(keys, BIAS, self.u), VALUES),
                               attention(q, keys, VALUES, BIAS))

    def test_orthogonal_equals_dropping_bias(self):
        self.assertAlmostEqual(attention((0., 4.), self.keys, VALUES), .5)

    def test_double_projection_overapplies_bias(self):
        self.assertAlmostEqual(attention((2., 4.), self.keys, VALUES), .9)
        self.assertAlmostEqual(attention((2., 4.), KEYS, VALUES, BIAS), .75)

    def test_no_direction_for_zero_mean(self):
        with self.assertRaises(ValueError):
            fit_direction([(1., 0.), (-1., 0.)])


if __name__ == "__main__":
    unittest.main()
