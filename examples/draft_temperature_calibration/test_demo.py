import itertools
import unittest

import demo


class SpeculativeVerification(unittest.TestCase):
    def test_argmax_preserved(self):
        self.assertEqual(max(range(3), key=demo.scale((.48, .32, .20), .5).__getitem__), 0)

    def test_sharpening_can_help_or_hurt(self):
        p, q = (.70, .20, .10), (.48, .32, .20)
        self.assertGreater(demo.verify(p, demo.scale(q, .5))[0], demo.verify(p, q)[0])
        self.assertLess(demo.verify(q, demo.scale(p, .5))[0], demo.verify(q, p)[0])
        self.assertLess(demo.verify(p, demo.scale(q, .25))[0],
                        demo.verify(p, demo.scale(q, .5))[0])

    def test_target_recovered_and_overlap_identity(self):
        dists = ((1., 0., 0.), (0., 0., 1.), (.7, .2, .1), (.48, .32, .20))
        for p, q in itertools.product(dists, repeat=2):
            with self.subTest(p=p, q=q):
                rate, observed = demo.verify(p, q)
                self.assertAlmostEqual(rate, 1 - .5 * sum(abs(a-b) for a, b in zip(p, q)))
                for actual, expected in zip(observed, p):
                    self.assertAlmostEqual(actual, expected)

    def test_zeros_and_invalid_temperature(self):
        self.assertEqual(demo.scale((1., 0.), .25), (1., 0.))
        with self.assertRaises(ValueError):
            demo.scale((1., 0.), 0.)
