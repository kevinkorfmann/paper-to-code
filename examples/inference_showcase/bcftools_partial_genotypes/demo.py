"""Call actual bcftools plugins on a deterministic synthetic VCF."""
from pathlib import Path
import subprocess
import unittest

HERE = Path(__file__).resolve().parent
TAGS = "AC,AN,AF,AC_Hemi,AC_Het,AC_Hom,NS"
QUERY = "%POS\\t%AC\\t%AN\\t%AF\\t%AC_Hemi\\t%AC_Het\\t%AC_Hom\\t%NS\\n"


def run(*args, data=None):
    return subprocess.run(["bcftools", *args], input=data, capture_output=True,
                          check=True).stdout


def rows(policy):
    if policy == "mask_partial":
        masked = run("+setGT", str(HERE / "fixture.vcf"), "-Ou", "--",
                     "-t", "./x", "-n", ".")
        tagged = run("+fill-tags", "-Ou", "--", "-t", TAGS, data=masked)
    elif policy in ("default", "drop_missing"):
        options = ["-d"] if policy == "drop_missing" else []
        tagged = run("+fill-tags", str(HERE / "fixture.vcf"), "-Ou",
                     "--", *options, "-t", TAGS)
    else:
        raise ValueError("unknown policy")
    table = run("query", "-f", QUERY, data=tagged).decode()
    return {int(fields[0]): tuple(fields[1:])
            for fields in (line.split("\t") for line in table.splitlines())}


def main():
    print("policy\tposition\tAC\tAN\tAF\tAC_Hemi\tAC_Het\tAC_Hom\tNS")
    for policy in ("default", "drop_missing", "mask_partial"):
        for pos, fields in rows(policy).items():
            print(policy, pos, *fields, sep="\t")


class Tests(unittest.TestCase):
    def test_partial_alt_default(self):
        # 0/0, 0/1, ./1, 1/. contribute six observed alleles, three ALT.
        self.assertEqual(rows("default")[10], ("3", "6", "0.5", "2", "1", "0", "4"))

    def test_drop_missing_is_not_complete_case(self):
        a, b = rows("default"), rows("drop_missing")
        for pos in a:
            self.assertEqual(a[pos][:3], b[pos][:3])
            self.assertEqual(a[pos][4:], b[pos][4:])
        self.assertEqual(b[10][3], "0")

    def test_partial_reference_also_counted(self):
        self.assertEqual(rows("default")[20][:3], ("1", "6", "0.166667"))
        self.assertEqual(rows("mask_partial")[20][:3], ("1", "4", "0.25"))

    def test_explicit_partial_mask(self):
        self.assertEqual(rows("mask_partial")[10], ("1", "4", "0.25", "0", "1", "0", "2"))
        self.assertEqual(rows("mask_partial")[50], ("0", "0", ".", "0", "0", "0", "0"))

    def test_actual_haploid_and_complete_controls(self):
        a, b, c = (rows(x) for x in ("default", "drop_missing", "mask_partial"))
        for pos in (30, 40):
            self.assertEqual(a[pos], b[pos])
            self.assertEqual(a[pos], c[pos])
        self.assertEqual(a[30][3], "1")

    def test_invalid_policy(self):
        with self.assertRaises(ValueError):
            rows("unknown")


if __name__ == "__main__":
    main()
