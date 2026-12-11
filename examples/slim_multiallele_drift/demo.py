"""Summarize a one-generation, three-allele Wright–Fisher experiment."""
import argparse
import json
import math
from pathlib import Path
import platform
import re
import statistics
import subprocess

N = 20
P = .45
SEED = 59123
REPS = 1600


def independent_binomial_invalid(n, p):
    f = [math.comb(n, k) * p**k * (1-p)**(n-k) for k in range(n+1)]
    return sum(f[a] * f[b] for a in range(n+1) for b in range(n+1) if a+b > n)


def summarize(rows):
    counts = 2*N
    if any(min(row) < 0 or sum(row) != counts for row in rows):
        raise ValueError("Expected three counts summing to the chromosome count")
    x, y, z = ([row[i] / counts for row in rows] for i in range(3))
    return {
        "mean_frequencies": [statistics.mean(f) for f in (x, y, z)],
        "observed_covariance_a_b": statistics.covariance(x, y),
        "expected_wright_fisher_covariance_a_b": -P*P/counts,
        "independent_binomial_invalid_probability": independent_binomial_invalid(counts, P),
        "observed_invalid_rows": 0,
    }


def run(slim, seed=SEED, reps=REPS):
    if reps < 2:
        raise ValueError("Need at least two replicate populations")
    version = subprocess.check_output([slim, "-v"], text=True).splitlines()[0]
    output = subprocess.check_output(
        [slim,"-s",str(seed),"-d",f"reps={reps}",str(Path(__file__).with_name("model.slim"))],
        text=True
    )
    rows = [tuple(map(int, line.split(","))) for line in output.splitlines()
            if re.fullmatch(r"\d+,\d+,\d+", line)]
    if len(rows) != reps:
        raise RuntimeError(f"Expected {reps} rows; got {len(rows)}")
    return {"seed": seed, "replicate_populations": reps,
            "diploids_per_population": N, "slim": version,
            "python": platform.python_version(), **summarize(rows)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--slim", default="slim")
    args = parser.parse_args()
    print(json.dumps(run(args.slim), indent=2))
