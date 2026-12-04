"""One pulse swapping whole diploids between two demes."""
import argparse
import json
from pathlib import Path
import statistics as stats
import subprocess

HERE = Path(__file__).resolve().parent
N, REPS, SEED = 100, 2048, 20261204


def simulate(slim, k):
    output = subprocess.run(
        [slim, "-s", str(SEED + k), "-d", f"K={k}", "-d", f"REPS={REPS}",
         str(HERE / "model.slim")], capture_output=True, text=True, check=True
    ).stdout
    rows = [tuple(map(int, row.split()[1:])) for row in output.splitlines()
            if row.startswith("COUNTS ")]
    if len(rows) != REPS:
        raise ValueError("Unexpected replicate count.")
    return rows


def expected_variance(k):
    return 2 * k * 0.2 * 0.8 * (N-k) / ((N-1) * N**2)


def run(slim):
    rows = simulate(slim, 20)
    a, b = ([c / (2*N) for c in col] for col in zip(*rows, strict=True))
    return {
        "diploids_per_deme": N, "replicates": REPS, "seed": SEED + 20,
        "means": [round(stats.mean(x), 6) for x in (a, b)],
        "variance_a": round(stats.variance(a), 9),
        "expected_variance_a": round(expected_variance(20), 9),
        "correlation": round(stats.correlation(a, b), 9),
        "pooled_counts": sorted({x + y for x, y in rows}),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--slim", default="slim")
    print(json.dumps(run(p.parse_args().slim), sort_keys=True, indent=2))
