import math
import random
import unittest

from demo import coordinate_readout, cube_readout, grouped_readout


class FusionTests(unittest.TestCase):
    def test_zero_input(self):
        self.assertEqual(cube_readout([0., 0., 0.]), (1.5, 8))

    def test_single_head(self):
        self.assertAlmostEqual(cube_readout([-1.5])[0], coordinate_readout([-1.5]))

    def test_sign_complement(self):
        q = [1., -3., .4]
        self.assertAlmostEqual(cube_readout(q)[0] + cube_readout([-x for x in q])[0], 3)

    def test_large_logits(self):
        self.assertEqual(cube_readout([-1000., 1000., 1000.]), (2.0, 8))

    def test_all_group_sizes(self):
        rng = random.Random(103)
        for d in range(1, 9):
            for _ in range(10):
                q = [rng.uniform(-8., 8.) for _ in range(d)]
                for size in range(1, d + 1):
                    result, count = grouped_readout(q, size)
                    self.assertAlmostEqual(result, coordinate_readout(q), places=12)
                    self.assertEqual(count,
                                     sum(2**len(q[i:i+size]) for i in range(0,d,size)))

    def test_six_coordinate_count(self):
        self.assertEqual([grouped_readout([1.] * 6, k)[1] for k in (1,2,3,6)],
                         [12, 12, 16, 64])

    def test_invalid(self):
        for q in ([], [math.nan], [math.inf], [0.] * 13):
            with self.assertRaises(ValueError):
                cube_readout(q)
        with self.assertRaises(ValueError):
            grouped_readout([0.], 0)


if __name__ == "__main__":
    unittest.main()
