from collections import Counter
import json
from pathlib import Path
import unittest
from .demo import naive, report, tile, tiled


class TestRecurrentTransformer(unittest.TestCase):
    def test_each_strict_causal_pair_once(self):
        for n in range(1, 65):
            visited = Counter()
            for t in range(1, n+1):
                keys, queries = tile(t, n)
                visited.update((q, k) for q in queries for k in keys)
            self.assertEqual(visited, {(q, k): 1 for q in range(n) for k in range(q)})

    def test_matches_dense_reference(self):
        for n in (0, 1, 2, 3, 5, 16, 17, 33):
            xs = tuple(((i*11+2) % 17 - 8)/5 for i in range(n))
            for scale in (-1, 0, 0.25, 1):
                ys, _, _ = tiled(xs, scale)
                expected = naive(xs, scale)
                self.assertEqual(len(ys), len(expected))
                for y, ref in zip(ys, expected):
                    self.assertAlmostEqual(y, ref, places=11)

    def test_current_key_is_not_recurrent(self):
        self.assertEqual(tiled([2])[0], [4])
        self.assertEqual(tiled([1, 0, 0], 0)[0], [2, 1, 1])
        self.assertEqual(naive([1, 0, 0], 0, recurrent=False), [2, 0.5, 1/3])

    def test_prefix_does_not_read_future(self):
        xs = [1, -0.3, 0.2, 0.7]
        self.assertEqual(tiled(xs)[0], tiled(xs + [3, 6])[0][:len(xs)])

    def test_large_finite_logits(self):
        xs = [1, 3, -4, 2, -1]
        for y, ref in zip(tiled(xs, 1000)[0], naive(xs, 1000)):
            self.assertAlmostEqual(y, ref)

    def test_report_counts_and_replay(self):
        result = report()
        self.assertEqual(result["off_diagonal_pairs"], 28)
        self.assertEqual(result["tiled_persistent_key_loads"], 12)
        expected = Path(__file__).with_name("expected.json").read_text()
        self.assertEqual(json.dumps(result, indent=2, sort_keys=True)+"\n", expected)

    def test_rejects_nonfinite_input(self):
        with self.assertRaises(ValueError):
            tiled([float("inf")])


if __name__ == "__main__":
    unittest.main()
