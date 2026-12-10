"""Run a seeded, one-generation viability experiment in SLiM 4.0.1."""
import argparse
import json
from pathlib import Path
import subprocess

MODEL = Path(__file__).with_name("model.slim")
N = 40_000
ARMS = [
    ("coupled", True, 0.1, 1.0),
    ("repulsion", False, 0.1, 1.0),
    ("unlinked", True, 0.5, 1.0),
    ("neutral", True, 0.1, 0.0),
]


def theory(coupling, r, s):
    direction = 1 if coupling else -1
    return {
        "A": 0.5 + direction * (1 - 2*r) * s / (2*(2+s)),
        "B": (1+s) / (2+s),
        "survival": ((2+s) / (2*(1+s)))**2,
    }


def run(executable="slim"):
    version = subprocess.check_output([executable, "-v"], text=True).splitlines()[0]
    if not version.startswith("SLiM version 4.0.1,"):
        raise RuntimeError(f"Expected SLiM 4.0.1; got {version}")
    rows = []
    for i, (name, coupling, r, s) in enumerate(ARMS):
        seed = 20261210 + i
        stdout = subprocess.check_output([
            executable, "-s", str(seed), "-d", f"N={N}", "-d",
            f"COUPLING={'T' if coupling else 'F'}", "-d", f"R={r}",
            "-d", f"S={s}", str(MODEL),
        ], text=True)
        line, = (x for x in stdout.splitlines() if x.startswith("COUNTS,"))
        n, kept, a, b, a_kept, b_kept = map(int, line.split(",")[1:])
        if n != N or not 0 < kept <= N or not (
            0 <= a_kept <= min(a, 2*kept) and 0 <= b_kept <= min(b, 2*kept)
        ):
            raise RuntimeError("Inconsistent simulator counts")
        rows.append({
            "arm": name, "seed": seed, "r": r, "s": s, "n": n, "kept": kept,
            "zygote_A": a/(2*n), "zygote_B": b/(2*n),
            "survivor_A": a_kept/(2*kept), "survivor_B": b_kept/(2*kept),
            "expected": theory(coupling, r, s),
        })
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slim", default="slim")
    print(json.dumps(run(parser.parse_args().slim), indent=2, sort_keys=True))
