"""Check seeded SLiM output against exact finite-census moments."""
import math
import statistics
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(rate, reps):
    stdout = subprocess.check_output(
        ["slim", "-s", "314159", "-d", f"U={rate}", "-d", f"R={reps}",
         str(HERE / "model.slim")], text=True
    )
    result = {"flip": [], "new": []}
    for line in stdout.splitlines():
        if line.startswith(("flip,", "new,")):
            model, count, heterozygosity = line.split(",")
            result[model].append((int(count), float(heterozygosity)))
    assert all(len(rows) == reps for rows in result.values())
    return result


def expected(rate, model):
    identity = 1.0
    for _ in range(25):
        after_mutation = ((1-rate)**2 * identity if model == "new"
                          else 0.5 + (1-2*rate)**2 * (identity-0.5))
        identity = 1/32 + (31/32) * after_mutation
    return 1 - identity


def main():
    assert all(rows == [(1, 0.0)] * 16 for rows in run(0.0, 16).values())
    assert all(rows == [(1, 0.0)] * 16 for key, rows in run(1.0, 16).items()
               if key == "flip")
    assert run(1.0, 16)["new"] == [(32, 31/32)] * 16
    for mode, rows in run(0.035, 2048).items():
        counts, hs = zip(*rows)
        assert min(counts) >= 1 and max(counts) <= (2 if mode == "flip" else 32)
        mean = statistics.mean(hs)
        se = statistics.stdev(hs) / math.sqrt(len(hs))
        truth = expected(0.035, mode)
        assert abs(mean - truth) < 5 * se, (mode, mean, se, truth)
        print(f"{mode}: mean_alleles={statistics.mean(counts):.5f} "
              f"H={mean:.5f} exact_H={truth:.5f} SE={se:.5f}")


if __name__ == "__main__":
    main()
