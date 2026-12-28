"""Exact enumeration and seeded SLiM/Eidos gamete-count demonstration."""
from collections import Counter
from itertools import product
from pathlib import Path
import argparse
import json
import subprocess

HERE = Path(__file__).resolve().parent
BITS = tuple(product(range(2), repeat=3))
PANELS = {"even": (0, 3, 5, 6), "full": tuple(range(8))}
MODES = {"linked": ((0, 0, 0), (1, 1, 1)), "independent": BITS}


def exact(panel, mode):
    """Enumerate equally likely ordered parental pairs and transmission masks."""
    tally = Counter()
    for h0, h1, mask in product(PANELS[panel], PANELS[panel], MODES[mode]):
        transmitted = tuple(BITS[(h0, h1)[m]][i] for i, m in enumerate(mask))
        tally[BITS.index(transmitted)] += 1
    total = sum(tally.values())
    return [tally[i] / total for i in range(8)]


def stats(counts):
    total = sum(counts)
    f = [x / total for x in counts]
    p = [sum(w * h[i] for w, h in zip(f, BITS)) for i in range(3)]
    d = [sum(w*h[i]*h[j] for w, h in zip(f, BITS)) - p[i]*p[j]
         for i, j in ((0, 1), (0, 2), (1, 2))]
    third = sum(w*(h[0]-p[0])*(h[1]-p[1])*(h[2]-p[2])
                for w, h in zip(f, BITS))
    return {"allele_frequencies": p, "pairwise_D": d, "third_central_moment": third,
            "even_frequency": sum(f[i] for i in PANELS["even"])}


def simulate(n=100000, seed=20261228, slim="slim"):
    raw = subprocess.check_output(
        [slim, "-s", str(seed), "-d", f"N={n}", str(HERE / "model.slim")], text=True)
    records = {}
    for line in raw.splitlines():
        if line.startswith("DATA,"):
            _, panel, mode, *values = line.split(",")
            key = f"{panel}_{mode}"
            counts = list(map(int, values))
            if key in records or len(counts) != 8 or min(counts) < 0 or sum(counts) != n:
                raise ValueError(f"Bad counts: {line}")
            records[key] = {"counts": counts, "observed": stats(counts),
                            "exact": stats(exact(panel, mode))}
    if set(records) != {f"{p}_{m}" for p,m in product(PANELS, MODES)}:
        raise ValueError("Incomplete simulation output")
    return {"n_per_arm": n, "seed": seed, "arms": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--slim", default="slim")
    args = parser.parse_args()
    print(json.dumps(simulate(args.n, args.seed, args.slim), indent=2, sort_keys=True))
