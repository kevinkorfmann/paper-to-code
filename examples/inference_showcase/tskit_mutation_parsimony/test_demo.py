from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import unittest
from demo import ALLELES, CASES, map_case


def brute_count(g, root):
    # Enumerate all states of both unknown samples and internal nodes,
    # with a virtual parent holding the supplied ancestral allele.
    edges = ((4, 0), (4, 1), (5, 2), (5, 3), (6, 4), (6, 5))
    return min(sum(s[a] != s[b] for a, b in edges) + (s[6] != ALLELES.index(root))
               for s in product(range(2), repeat=7)
               if all(x == -1 or s[i] == x for i, x in enumerate(g)))


class MapTest(unittest.TestCase):
    def test_root_can_flip_inferred_change_without_changing_tips(self):
        a, g = [map_case(x, root) for _, x, root in CASES[:2]]
        self.assertEqual(a["changes"], [[4, "G"]])
        self.assertEqual(g["changes"], [[5, "A"]])
        self.assertEqual(a["reconstructed"], g["reconstructed"])

    def test_matches_brute_force_minimum_and_visible_tips(self):
        for name, g, root in CASES:
            with self.subTest(name=name):
                result = map_case(g, root)
                self.assertEqual(len(result["changes"]), brute_count(g, root))
                for i, x in enumerate(g):
                    if x >= 0:
                        self.assertEqual(result["reconstructed"][i], ALLELES[x])

    def test_missing_call_relaxes_minimum(self):
        self.assertEqual([len(map_case(g, r)["changes"]) for _, g, r in CASES],
                         [1, 1, 2, 1])
        self.assertEqual(map_case([1, -1, 1, -1], "A")["changes"], [[6, "G"]])

    def test_exact_output_replay(self):
        root = Path(__file__).resolve().parent
        actual = subprocess.check_output([sys.executable, str(root / "demo.py")],
                                         text=True)
        self.assertEqual(actual, (root / "expected.json").read_text())
        self.assertEqual(len(json.loads(actual)), 4)


if __name__ == "__main__":
    unittest.main()
