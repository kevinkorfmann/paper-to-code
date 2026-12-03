"""One generation of asymmetric heterozygote advantage in SLiM 4.0.1."""

import argparse
import json
from pathlib import Path
import statistics
import subprocess

HERE = Path(__file__).resolve().parent
N = 100
REPS = 1024
STARTS = (0.1, 0.4, 0.7)
SEEDS = (20261203, 20261204, 20261205)


def expected_p(p):
    q = 1 - p
    weights = (0.7 * p*p, 2 * p*q, 0.8 * q*q)
    return (weights[0] + 0.5 * weights[1]) / sum(weights)


def run(slim):
    rows = []
    for p, seed in zip(STARTS, SEEDS, strict=True):
        result = subprocess.run(
            [slim, "-s", str(seed), "-d", f"P={p}", "-d", f"REPS={REPS}",
             str(HERE / "model.slim")],
            check=True, capture_output=True, text=True,
        )
        counts = [int(line.split()[1]) for line in result.stdout.splitlines()
                  if line.startswith("COUNT ")]
        if len(counts) != REPS or any(not 0 <= x <= 2*N for x in counts):
            raise ValueError("Incomplete or invalid genotype counts.")
        values = [x / (2*N) for x in counts]
        rows.append({
            "start_p": p, "seed": seed,
            "expected_change": round(expected_p(p) - p, 6),
            "mean_change": round(statistics.mean(values) - p, 6),
            "monte_carlo_se": round(statistics.stdev(values) / len(values)**0.5, 6),
        })
    return {"diploids": N, "replicates_per_start": REPS, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slim", default="slim")
    print(json.dumps(run(parser.parse_args().slim), sort_keys=True, indent=2))
