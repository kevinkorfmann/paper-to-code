"""Measure phased LD when the same founding haplotypes are paired differently."""
import json
from pathlib import Path
import statistics
import subprocess

N = 100
REPS = 256
SEED = 20261201
MODEL = Path(__file__).with_name("model.slim")
CASES = ((False, 0), (False, 0.25), (True, 0.25))


def run(random_pairing, rate):
    cmd = ["slim", "-s", str(SEED), "-d", f"N={N}", "-d", f"REPS={REPS}",
           "-d", f"RATE={rate}", "-d", "RANDOM_PAIRING=" + ("T" if random_pairing else "F"),
           str(MODEL)]
    out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    groups = [[] for _ in range(5)]
    for line in out.splitlines():
        if line.startswith("LD "):
            t, a, b, ab = map(int, line.split()[1:])
            a, b, ab = (v / (2 * N) for v in (a, b, ab))
            groups[t].append((ab - a * b, a, b))
    if any(len(group) != REPS for group in groups):
        raise ValueError("Missing or repeated output")
    return groups


def first_meiosis_ld(random_pairing, rate):
    frac_double_hets = N / (2 * N - 1) if random_pairing else 1
    return 0.25 - rate * frac_double_hets / 2


def report():
    results = {}
    for paired, rate in CASES:
        groups = run(paired, rate)
        label = f"{'random' if paired else 'all_heterozygotes'}_r{rate}"
        results[label] = {
            "mean_D": [round(statistics.mean(row[0] for row in g), 6) for g in groups],
            "first_meiosis_gamete_D": round(first_meiosis_ld(paired, rate), 6),
        }
    return {"N": N, "replicates_per_case": REPS, "seed_per_case": SEED, "cases": results}


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
