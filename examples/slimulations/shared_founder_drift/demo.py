"""Two-generation neutral allele-count model; SLiM/Eidos supplies all draws."""
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import unittest

HERE = Path(__file__).resolve().parent
N = 20
REPS = 50000
SEED = 20261229


def exact(n):
    variance = 0.25 * (1 - (1 - 1/n)**2)
    shared = 0.25 / n
    return {
        "variance": variance,
        "shared_covariance": shared,
        "independent_covariance": 0.0,
        "shared_mean_squared_difference": 2*(variance-shared),
        "independent_mean_squared_difference": 2*variance,
    }


def enumerate_transitions(n):
    """Independent exact finite sum over founder counts and offspring moments."""
    probs = [math.comb(n, k) * 0.5**n for k in range(n+1)]
    first_mean = sum(w * k/n for k, w in enumerate(probs))
    first_second = sum(w * (k/n)**2 for k, w in enumerate(probs))
    second = sum(w * ((k/n)**2 + (k/n)*(1-k/n)/n)
                 for k, w in enumerate(probs))
    return second - first_mean**2, first_second-first_mean**2


def run(n=N, reps=REPS, seed=SEED):
    slim = os.environ.get("SLIM_BIN", "slim")
    process = subprocess.run([slim, "-s", str(seed), "-d", f"COPIES={n}",
                              "-d", f"REPS={reps}", str(HERE/"model.slim")],
                             check=True, capture_output=True, text=True)
    data = {}
    for line in process.stdout.splitlines():
        if line.startswith("DATA,"):
            _, mode, label, *raw = line.split(",")
            counts = tuple(map(int, raw))
            if (mode, label) in data or len(counts) != reps or any(not 0 <= x <= n for x in counts):
                raise ValueError("invalid simulation output")
            data[mode, label] = [x/n for x in counts]
    if set(data) != {(m,l) for m in ("shared","independent") for l in ("a","b")}:
        raise ValueError("missing arm")
    result = {}
    for mode in ("shared", "independent"):
        a, b = (data[mode, s] for s in ("a","b"))
        ma, mb = statistics.mean(a), statistics.mean(b)
        result[mode] = {
            "mean_a": ma, "mean_b": mb,
            "variance_a": statistics.pvariance(a),
            "variance_b": statistics.pvariance(b),
            "covariance": statistics.mean((x-ma)*(y-mb) for x,y in zip(a,b)),
            "mean_squared_difference": statistics.mean((x-y)**2 for x,y in zip(a,b))
        }
    return result


def output():
    return json.dumps({"copies":N,"replicates_per_arm":REPS,"seed":SEED,
                       "expected":{k:round(v,6) for k,v in exact(N).items()},
                       "observed":{m:{k:round(v,6) for k,v in row.items()}
                                   for m,row in run().items()}}, indent=2)


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.values = run()

    def test_exact_formula(self):
        for n in (2, 7, 20, 100):
            var,cov = enumerate_transitions(n)
            self.assertAlmostEqual(var, exact(n)["variance"])
            self.assertAlmostEqual(cov, exact(n)["shared_covariance"])

    def test_marginal_means(self):
        for row in self.values.values():
            for k in ("mean_a","mean_b"):
                self.assertAlmostEqual(row[k], .5, delta=.003)

    def test_marginal_variance(self):
        for row in self.values.values():
            for k in ("variance_a", "variance_b"):
                self.assertAlmostEqual(row[k], exact(N)["variance"], delta=.001)

    def test_covariances(self):
        self.assertAlmostEqual(self.values["shared"]["covariance"], 0.0125, delta=.001)
        self.assertAlmostEqual(self.values["independent"]["covariance"], 0.0, delta=.001)

    def test_squared_difference(self):
        for mode,row in self.values.items():
            self.assertAlmostEqual(row["mean_squared_difference"],
                                   exact(N)[f"{mode}_mean_squared_difference"],delta=.0015)

    def test_replay(self):
        self.assertEqual(run(n=10,reps=512,seed=19), run(n=10,reps=512,seed=19))


if __name__ == "__main__":
    print(output())
