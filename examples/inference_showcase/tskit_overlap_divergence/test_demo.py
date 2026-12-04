import json
import unittest
from pathlib import Path
from demo import cross, fixture, run


class TestGroups(unittest.TestCase):
    def test_explicit_calls(self):
        self.assertEqual(fixture().genotype_matrix().tolist(), [[0, 1, 1]])

    def test_cross_overlap_keeps_self_pairs(self):
        self.assertEqual(run()["cross_overlapping"], 0.5)
        self.assertAlmostEqual(run()["cross_distinct_pairs_only"], 2 / 3)

    def test_duplicate_group_is_not_within_group(self):
        self.assertEqual(run()["cross_identical_duplicates_in_two_sets"], 0.5)
        self.assertEqual(run()["within_one_set"], 1.0)

    def test_disjoint_control(self):
        self.assertEqual(cross(fixture(), [[0], [1, 2]]), 1.0)

    def test_replay(self):
        self.assertEqual(run(), json.loads(Path(__file__).with_name(
            "sample_output.json").read_text()))


if __name__ == "__main__":
    unittest.main()
