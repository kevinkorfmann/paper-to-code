"""Run SLiM 4.0.1 and compare sex-specific frequencies to transmission theory."""
import argparse
import json
from pathlib import Path
import re
import subprocess

HERE = Path(__file__).parent
N, REPS = 80, 256
SEEDS = {"X": 20261209, "A": 20261210}


def theory(chrom, female, male):
    mean = (female + male) / 2
    return mean, female if chrom == "X" else mean


def pooled(female, male, chrom):
    return (2 * female + male) / 3 if chrom == "X" else (female + male) / 2


def run(chrom, slim):
    output = subprocess.run(
        [slim, "-s", str(SEEDS[chrom]), "-d", f'CHROM="{chrom}"',
         "-d", f"N={N}", "-d", f"REPS={REPS}", str(HERE / "model.slim")],
        check=True, capture_output=True, text=True,
    ).stdout
    rows = []
    pf, pm = 1.0, 0.0
    for line in output.splitlines():
        if not re.match(r"^counts,\d+,", line):
            continue
        t, kf, nf, km, nm = map(int, line.split(",")[1:])
        if t != len(rows) or not (0 <= kf <= nf and 0 <= km <= nm):
            raise ValueError(f"Bad SLiM row: {line}")
        rows.append({
            "generation": t,
            "female_marked_total": [kf, nf],
            "male_marked_total": [km, nm],
            "female_observed": round(kf / nf, 5),
            "male_observed": round(km / nm, 5),
            "pooled_observed": round((kf + km) / (nf + nm), 5),
            "female_expected": pf,
            "male_expected": pm,
            "pooled_expected": round(pooled(pf, pm, chrom), 5),
        })
        pf, pm = theory(chrom, pf, pm)
    if len(rows) != 6:
        raise ValueError("SLiM did not report all six generations")
    return rows


def summary(slim="slim"):
    version = subprocess.run([slim, "-v"], check=True, capture_output=True, text=True).stdout
    if not re.search(r"^SLiM version 4\.0\.1(?:,|\s|$)", version, re.MULTILINE):
        raise ValueError("This seeded fixture requires SLiM 4.0.1")
    return {"slim_version": "4.0.1", "diploids_per_replicate": N,
            "replicates_per_arm": REPS, "seeds": SEEDS,
            "arms": {c: run(c, slim) for c in SEEDS}}


def render(result):
    return json.dumps(result, indent=2, sort_keys=True) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--slim", default="slim")
    ap.add_argument("--check-sample", action="store_true")
    args = ap.parse_args()
    output = render(summary(args.slim))
    if args.check_sample:
        if output != (HERE / "expected.json").read_text():
            raise SystemExit("Seeded sample output changed")
        print("Exact seeded replay passed.")
    else:
        print(output, end="")
