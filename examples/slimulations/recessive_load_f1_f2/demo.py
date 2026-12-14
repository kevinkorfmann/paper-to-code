"""Reproduce the two-locus recessive masking example in SLiM 4.0.1."""
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
SEED = 627119


def run():
    output = subprocess.run(
        [os.environ.get("SLIM_BIN", "slim"), "-s", str(SEED), str(HERE / "model.slim")],
        check=True, capture_output=True, text=True,
    ).stdout
    return [line for line in output.splitlines()
            if line.startswith(("founders,", "F1,", "F2,"))]


if __name__ == "__main__":
    print("group,n,homozygous_mutant_left,homozygous_mutant_right,both,mean_relative_viability")
    print(*run(), sep="\n")
