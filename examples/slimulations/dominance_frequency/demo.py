"""One Wright–Fisher generation from exact Hardy–Weinberg founder counts."""
import json
from pathlib import Path
import statistics
import subprocess

HERE = Path(__file__).resolve().parent
REPS = 1024
COPIES = 800


def expected(p, h, s):
    q = 1 - p
    weights = (q * q, 2 * p * q * (1 + h * s), p * p * (1 + s))
    return (weights[1] / 2 + weights[2]) / sum(weights)


def run(p, h, s, seed, reps=REPS):
    args = ["slim", "-s", str(seed)]
    for key, value in (("P", p), ("H", h), ("S", s), ("REPS", reps)):
        args += ["-d", f"{key}={value}"]
    stdout = subprocess.run(
        args + [str(HERE / "model.slim")], capture_output=True, text=True, check=True
    ).stdout
    counts = [int(x.split()[1]) for x in stdout.splitlines() if x.startswith("COUNT ")]
    if len(counts) != reps or any(not 0 <= x <= COPIES for x in counts):
        raise ValueError("Unexpected offspring allele counts")
    return [x / COPIES for x in counts]


def design():
    for index, (p, h, s) in enumerate(
        (p, h, s) for p in (0.1, 0.9) for h, s in
        ((0.0, 0.2), (0.5, 0.2), (1.0, 0.2), (0.5, 0.0))
    ):
        yield p, h, s, 202612020 + index


def main():
    rows = []
    for p, h, s, seed in design():
        values = run(p, h, s, seed)
        rows.append(dict(p=p, h=h, s=s, seed=seed,
                         expected_delta=round(expected(p, h, s) - p, 8),
                         observed_delta=round(statistics.mean(values) - p, 8),
                         mc_se=round(statistics.stdev(values) / len(values)**0.5, 8)))
    print(json.dumps({"diploids": 400, "replicates_per_cell": REPS, "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
