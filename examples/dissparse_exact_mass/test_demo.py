import math
import random
import unittest

import demo


class ExactMassTests(unittest.TestCase):
    def test_examples(self):
        r = demo.example()
        self.assertEqual(r["peaky"]["top_p_0.9"]["tokens"], 1)
        self.assertEqual(r["diffuse"]["top_p_0.9"]["tokens"], 8)
        self.assertEqual(r["diffuse"]["top_k_3"]["absolute_error"], 0.625)

    def test_smallest_prefix_and_scalar_bound(self):
        rng = random.Random(20261201)
        for _ in range(50):
            s = [rng.uniform(-8, 8) for _ in range(11)]
            v = [rng.uniform(-4, 4) for _ in s]
            w = demo.probabilities(s)
            for p in (0.25, 0.5, 0.9, 0.99):
                keep = demo.select_top_p(s, w, p)
                retained = math.fsum(w[i] for i in keep)
                self.assertGreaterEqual(retained, p)
                self.assertLess(math.fsum(w[i] for i in keep[:-1]), p)
                dense = demo.readout(w, v, range(len(s)))
                error = abs(dense - demo.readout(w, v, keep))
                self.assertLessEqual(error, (1 - retained) * (max(v) - min(v)) + 1e-12)

    def test_masks_and_ties(self):
        s = [-math.inf, 1000, 1000, 1000]
        w = demo.probabilities(s)
        self.assertEqual(w[0], 0)
        self.assertEqual(demo.select_top_p(s, w, 0.5), [1, 2])
        self.assertEqual(demo.select_top_p(s, w, 1), [1, 2, 3])
        with self.assertRaises(ValueError):
            demo.probabilities([-math.inf])

    def test_target_validation(self):
        for p in (0, 2, math.nan):
            with self.assertRaises(ValueError):
                demo.select_top_p([0], [1], p)
