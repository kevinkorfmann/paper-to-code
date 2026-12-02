"""A deterministic allele-read-fraction demo using real bcftools output."""
from fractions import Fraction
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
MODES = {
    "default": [],
    "keep_sum": ["--keep-sum", "AD"],
    "keep_sum_missing_gt": ["--keep-sum", "AD", "--multi-overlaps", "."],
}
FORMAT = r"%POS\t%REF\t%ALT[\t%SAMPLE\t%GT\t%AD\t%DP]\n"
CUTOFF = Fraction(35, 100)


def split(mode):
    normalized = subprocess.run(
        ["bcftools", "norm", "-m", "-any", *MODES[mode], str(HERE / "synthetic.vcf")],
        check=True, capture_output=True, text=True,
    ).stdout
    queried = subprocess.run(
        ["bcftools", "query", "-f", FORMAT],
        input=normalized, check=True, capture_output=True, text=True,
    ).stdout
    rows = []
    for line in queried.splitlines():
        pos, ref, alt, *data = line.split("\t")
        for sample, gt, depths, dp in zip(*(iter(data),) * 4, strict=True):
            ad = [int(x) for x in depths.split(",")]
            if len(ad) != 2 or min(ad) < 0 or sum(ad) == 0:
                raise ValueError(f"Expected two nonnegative depths with positive sum: {depths}")
            frac = Fraction(ad[1], sum(ad))
            rows.append(dict(pos=int(pos), ref=ref, alt=alt, sample=sample, gt=gt,
                             ad=ad, dp=int(dp), alt_fraction=str(frac),
                             passes_toy_cutoff=frac >= CUTOFF))
    return rows


if __name__ == "__main__":
    print(json.dumps({mode: split(mode) for mode in MODES}, indent=2))
