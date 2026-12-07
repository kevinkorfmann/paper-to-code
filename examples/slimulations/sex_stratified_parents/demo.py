"""One neutral autosomal generation with separate parental pools."""
import argparse
import json
from pathlib import Path
import re
import statistics
import subprocess

HERE = Path(__file__).resolve().parent
N = 100
REPS = 2048
PANELS = {
    "same_frequency": (45, 5, 2026120701),
    "different_frequencies": (36, 14, 2026120702),
}


def expected(f_copies, m_copies):
    pf, pm = f_copies / 180, m_copies / 20
    return {
        "parental_census_frequency": (f_copies + m_copies) / 200,
        "offspring_frequency": (pf + pm) / 2,
        "offspring_heterozygosity": pf * (1 - pm) + pm * (1 - pf),
    }


def run(slim, f_copies, m_copies, seed, reps=REPS):
    job = subprocess.run(
        [slim, "-s", str(seed), "-d", f"REPS={reps}",
         "-d", f"F_COPIES={f_copies}", "-d", f"M_COPIES={m_copies}",
         str(HERE / "model.slim")],
        capture_output=True, text=True, timeout=90, check=True,
    )
    rows = [(int(c), int(h)) for c, h in re.findall(
        r"^RESULT (\d+) (\d+)$", job.stdout, re.MULTILINE)]
    if len(rows) != reps or any(
        c > 2 * N or h > min(c, 2 * N - c) or (c - h) % 2 for c, h in rows
    ):
        raise ValueError("Missing or invalid SLiM offspring counts.")
    return rows


def summary(slim):
    version = subprocess.run([slim, "-v"], capture_output=True, text=True,
                             timeout=10, check=True).stdout.splitlines()[0]
    if version.split(",")[0] != "SLiM version 4.0.1":
        raise ValueError("The reference build uses SLiM 4.0.1.")
    result = {"slim": "4.0.1", "replicates_per_panel": REPS, "panels": {}}
    for name, (f, m, seed) in PANELS.items():
        rows = run(slim, f, m, seed)
        result["panels"][name] = {
            "dam_copies": f, "sire_copies": m, "seed": seed,
            "offspring_frequency": round(statistics.mean(c / (2 * N) for c, _ in rows), 8),
            "offspring_heterozygosity": round(statistics.mean(h / N for _, h in rows), 8),
            "expected": {key: round(val, 8) for key, val in expected(f, m).items()},
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slim", default="slim")
    parser.add_argument("--check-sample", action="store_true")
    args = parser.parse_args()
    rendered = json.dumps(summary(args.slim), indent=2, sort_keys=True) + "\n"
    if args.check_sample:
        if rendered.encode() != (HERE / "sample_output.json").read_bytes():
            raise SystemExit("output differs from sample_output.json")
    else:
        print(rendered, end="")
