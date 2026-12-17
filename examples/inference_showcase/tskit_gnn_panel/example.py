"""Two synthetic trees, two reference panels, one focal haplotype."""
import unittest

import numpy as np
import tskit


def sequence():
    t = tskit.TableCollection(10)
    for _ in range(4):
        t.nodes.add_row(flags=tskit.NODE_IS_SAMPLE, time=0)
    # Samples: focal=0, A-near=1, A-far=2, B=3.
    for time in (1, 2, 3):
        t.nodes.add_row(time=time)
    for left, right, sister, other in ((0, 3, 1, 3), (3, 10, 3, 1)):
        for parent, child in ((4, 0), (4, sister), (5, 4), (5, other),
                              (6, 5), (6, 2)):
            t.edges.add_row(left, right, parent, child)
    t.sort()
    return t.tree_sequence()


def score(ts, a, b):
    return ts.genealogical_nearest_neighbours([0], [a, b])[0]


class TestGNN(unittest.TestCase):
    def test_tree_spans_and_near_sisters(self):
        self.assertEqual([(t.span, t.parent(0), t.parent(1), t.parent(3))
                          for t in sequence().trees()],
                         [(3, 4, 4, 5), (7, 4, 5, 4)])

    def test_span_weighting(self):
        np.testing.assert_allclose(score(sequence(), [1], [3]), [.3, .7])

    def test_equal_size_different_representative(self):
        np.testing.assert_allclose(score(sequence(), [2], [3]), [0, 1])

    def test_focal_ignored_in_reference(self):
        np.testing.assert_allclose(score(sequence(), [0, 2], [3]), [0, 1])


if __name__ == "__main__":
    ts = sequence()
    for label, a in (("A-near", [1]), ("A-far", [2])):
        pa, pb = score(ts, a, [3])
        print(f"{label:6s}: A={pa:.3f}, B={pb:.3f}")
