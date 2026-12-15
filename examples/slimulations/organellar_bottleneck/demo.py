"""Reproduce the neutral copy-number bottleneck toy."""
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
SEED = 627121


def run():
    output = subprocess.run(
        [os.environ.get("SLIM_BIN", "slim"), "-s", str(SEED), str(HERE / "model.slim")],
        check=True, capture_output=True, text=True,
    ).stdout
    return [s for s in output.splitlines() if s.startswith(("10,", "100,"))]


if __name__ == "__main__":
    print("founding_copies,replicates,marker_lost,mean_fraction,sample_variance")
    print(*run(), sep="\n")
