"""Exact synthetic counterexample to commuting sample subsetting and filtering."""
from pathlib import Path
import subprocess
import unittest

VCF = str(Path(__file__).with_name("toy.vcf"))
EXPR = "INFO/AC / INFO/AN >= 0.4"
SUBSET = ["-s", "A1,A2"]
FILTER = ["-i", EXPR]

def view(args, data=None):
    cmd = ["bcftools", "view", *args, VCF if data is None else "-"]
    return subprocess.run(cmd, input=data, capture_output=True, check=True).stdout

def counts(data):
    parsed = {}
    for line in data.decode().splitlines():
        chrom, pos, _, ref, alt, qual, filt, info, fmt, *gt = line.split("\t")
        tags = dict(item.split("=") for item in info.split(";"))
        ac, an = int(tags["AC"]), int(tags["AN"])
        alleles = [int(a) for call in gt for a in call.split("/")]
        assert ac == sum(alleles) and an == len(alleles)
        parsed[int(pos)] = (ac, an)
    return parsed

def results():
    return {
        "full_panel": counts(view(["-H"])),
        "subset_only": counts(view([*SUBSET, "-H"])),
        "combined": counts(view([*SUBSET, *FILTER, "-H"])),
        "filter_then_subset": counts(view([*SUBSET, "-H"], view([*FILTER, "-Ou"]))),
        "subset_then_filter": counts(view([*FILTER, "-H"], view([*SUBSET, "-Ou"]))),
    }

def report():
    return "operation\tposition:AC/AN\n" + "".join(
        name + "\t" + ",".join(f"{p}:{ac}/{an}" for p, (ac, an) in rows.items()) + "\n"
        for name, rows in results().items()
    )

class TestSubsetting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = results()
    def test_full_counts(self):
        self.assertEqual(self.r["full_panel"], {10: (4,8), 20: (2,8), 30: (4,8), 40: (1,8)})
    def test_subset_counts(self):
        self.assertEqual(self.r["subset_only"], {10: (0,4), 20: (2,4), 30: (2,4), 40: (0,4)})
    def test_combined_uses_full_panel_filter(self):
        self.assertEqual(self.r["combined"], {10: (0,4), 30: (2,4)})
        self.assertEqual(self.r["combined"], self.r["filter_then_subset"])
    def test_subset_first_filters_subset(self):
        self.assertEqual(self.r["subset_then_filter"], {20: (2,4), 30: (2,4)})
    def test_exact_replay(self):
        self.assertEqual(report(), Path(__file__).with_name("expected.tsv").read_text())

if __name__ == "__main__":
    print(report(), end="")
