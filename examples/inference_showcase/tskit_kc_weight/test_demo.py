import math
import unittest

import demo


class DistanceTests(unittest.TestCase):
    def test_closed_form(self):
        rows = demo.results()
        for weight, result in rows.items():
            # Two shared cherries each gain 18 generations of root-to-MRCA length.
            self.assertAlmostEqual(result["same_split_older_root"],
                                   math.sqrt(2) * 18 * float(weight), places=6)
            # Four different cherry indicators change by one unit. Topology and
            # root-to-MRCA length vectors coincide for these shallow trees.
            self.assertEqual(result["different_split_same_ages"], 2)

    def test_comparison_reverses(self):
        rows = demo.results()
        shallow, mixed = rows["0.0"], rows["0.1"]
        self.assertLess(shallow["same_split_older_root"], shallow["different_split_same_ages"])
        self.assertGreater(mixed["same_split_older_root"], mixed["different_split_same_ages"])

    def test_symmetry_and_self_distance(self):
        first = demo.make_tree(((0, 1), (2, 3)), 2)
        second = demo.make_tree(((0, 2), (1, 3)), 2)
        self.assertEqual(first.kc_distance(first, lambda_=0.5), 0)
        self.assertEqual(first.kc_distance(second, lambda_=0.5),
                         second.kc_distance(first, lambda_=0.5))
