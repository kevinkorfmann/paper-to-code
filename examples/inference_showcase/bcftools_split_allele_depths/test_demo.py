from pathlib import Path
import subprocess
import sys
import unittest

from demo import MODES, split


class SplitDepthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = {mode: {(r["pos"], r["alt"], r["sample"]): r for r in split(mode)}
                    for mode in MODES}

    def test_exact_depths_and_fractions(self):
        for alt, default, keep, default_frac, keep_frac in [
            ("C", [12, 8], [19, 8], "2/5", "8/27"),
            ("G", [12, 7], [20, 7], "7/19", "7/27"),
        ]:
            key = (101, alt, "SYN1")
            d, k = self.rows["default"][key], self.rows["keep_sum"][key]
            self.assertEqual((d["ad"], k["ad"]), (default, keep))
            self.assertEqual((d["alt_fraction"], k["alt_fraction"]), (default_frac, keep_frac))
            self.assertEqual((d["dp"], k["dp"]), (27, 27))
            self.assertTrue(d["passes_toy_cutoff"])
            self.assertFalse(k["passes_toy_cutoff"])

    def test_retained_alt_depth_and_site_totals(self):
        self.assertEqual(len(self.rows["keep_sum"]), 6)
        for key, row in self.rows["keep_sum"].items():
            self.assertEqual(sum(row["ad"]), row["dp"])
            self.assertEqual(row["ad"][1], self.rows["default"][key]["ad"][1])

    def test_gt_policy_does_not_change_ad(self):
        self.assertEqual(self.rows["keep_sum_missing_gt"][101, "C", "SYN1"]["gt"], "1/.")
        self.assertEqual(self.rows["keep_sum_missing_gt"][101, "G", "SYN1"]["gt"], "./1")
        for key, row in self.rows["keep_sum_missing_gt"].items():
            self.assertEqual(row["ad"], self.rows["keep_sum"][key]["ad"])

    def test_unsplit_control(self):
        for sample in ("SYN1", "SYN2"):
            key = (202, "T", sample)
            for mode in MODES:
                self.assertEqual(self.rows[mode][key], self.rows["default"][key])

    def test_exact_replay(self):
        here = Path(__file__).resolve().parent
        self.assertEqual(subprocess.check_output([sys.executable, here / "demo.py"]),
                         (here / "sample_output.json").read_bytes())
