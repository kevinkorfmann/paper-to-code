from pathlib import Path
import subprocess
import sys
import unittest

from demo import fixed_supports, gated_support, read_writes


class LoomPortsTests(unittest.TestCase):
    def test_exact_contraction(self):
        keys = ((-1, 2, 0), (3, 0, 1), (1, -2, 2))
        values = ((4, 2), (-2, 5), (8, -3))
        queries = ((2, -3, 1), (0, 1, 3))
        _, observed = read_writes(keys, values, queries)
        expected = []
        for q in queries:
            coeffs = [sum(a * b for a, b in zip(q, k)) for k in keys]
            expected.append([sum(c * x for c, x in zip(coeffs, xs)) for xs in zip(*values)])
        self.assertEqual(observed, expected)

    def test_routes_swap_without_changing_content(self):
        keys = ((1, 0), (0, 1))
        values = ((2, 5), (7, 11))
        for queries, expected in ((keys, [[2, 5], [7, 11]]),
                                  (keys[::-1], [[7, 11], [2, 5]])):
            memory, outputs = read_writes(keys, values, queries)
            self.assertEqual(memory, [[2, 5], [7, 11]])
            self.assertEqual(outputs, expected)

    def test_one_slot_aliases(self):
        _, outputs = read_writes(((1,), (1,)), ((2, 5), (7, 11)), ((1,), (1,)))
        self.assertEqual(outputs, [[9, 16], [9, 16]])

    def test_no_single_mask_routes_both(self):
        identity, swapped = ((1, 0), (0, 1)), ((0, 1), (1, 0))
        self.assertEqual(list(fixed_supports((identity,))), [identity])
        self.assertEqual(list(fixed_supports((swapped,))), [swapped])
        self.assertEqual(list(fixed_supports((identity, swapped))), [])
        self.assertEqual(gated_support(((1, 1), (1, 1)), (1, 0), (1, 1)),
                         ((1, 1), (0, 0)))

    def test_checked_output(self):
        here = Path(__file__).resolve().parent
        observed = subprocess.check_output([sys.executable, here / "demo.py"])
        self.assertEqual(observed, (here / "sample_output.json").read_bytes())
