"""One-generation gametic ancestry switches with fixed adjacent rates."""
import argparse
import json
from pathlib import Path
import re
import subprocess

HERE = Path(__file__).parent
N = 20_000
TREATMENTS = (("independent", 0.04, 82026121),
              ("no_double_switch", 0.0, 82026122))


def theory(double):
    if not 0 <= double <= 0.2:
        raise ValueError("double-switch mass must be in [0, 0.2]")
    return (0.6 + double, 0.2 - double, 0.2 - double, double)


def parse(text, total):
    rows = [line.split(",")[1:] for line in text.splitlines()
            if line.startswith("COUNTS,")]
    if len(rows) != 1 or len(rows[0]) != 9:
        raise ValueError("expected one counts row with nine integers")
    values = tuple(map(int, rows[0]))
    draw, marker, endpoint = values[:4], values[4:8], values[8]
    if (min(values) < 0 or draw != marker or sum(marker) != total
            or endpoint != marker[1] + marker[2]):
        raise ValueError("inconsistent gamete counts")
    return marker


def simulate(slim="slim"):
    v = subprocess.check_output([slim, "-v"], text=True)
    if not re.search(r"^SLiM version 4\.0\.1(?:,|\s|$)", v, re.MULTILINE):
        raise SystemExit("use SLiM 4.0.1")
    out = {}
    for name, double, seed in TREATMENTS:
        result = subprocess.check_output(
            [slim, "-s", str(seed), "-d", f"N={N}", "-d", f"DOUBLE={double}",
             str(HERE / "model.slim")], text=True, timeout=30
        )
        m = parse(result, 2 * N)
        out[name] = {
            "seed": seed,
            "state_counts": m,
            "expected_state_probabilities": [round(x, 6) for x in theory(double)],
            "adjacent_fraction": [(m[1]+m[3])/(2*N), (m[2]+m[3])/(2*N)],
            "outer_fraction": (m[1]+m[2])/(2*N),
        }
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--slim", default="slim")
    p.add_argument("--check-sample", action="store_true")
    args = p.parse_args()
    rendered = json.dumps(simulate(args.slim), indent=2, sort_keys=True) + "\n"
    if args.check_sample:
        if rendered.encode() != (HERE / "sample_output.json").read_bytes():
            raise SystemExit("sample differs")
        print("sample matches exactly")
    else:
        print(rendered, end="")
