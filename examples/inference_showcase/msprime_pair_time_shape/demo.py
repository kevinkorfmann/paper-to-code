"""Compare pairwise coalescence-time distributions under specified island models."""
import json
import msprime
import numpy as np

N = 1000
TIME = 2000
STEPS = np.unique(np.r_[0, np.geomspace(1, 2e6, 1500), TIME])


def analytic(n, m):
    """Conditional waiting times from the same- and different-deme states."""
    c = 1 / (2*n)
    if m == 0:
        return 1 / c, float("inf")
    rates = np.array([[c + 2*m, -2*m], [-2*m, 2*m]])
    return tuple(np.linalg.solve(rates, [1, 1]))


def summarize(debugger, lineages):
    rate, survival = debugger.coalescence_rate_trajectory(STEPS, lineages)
    if survival[-1] >= 0.5:
        raise ValueError("Time grid does not bracket the median")
    return {
        "mean": round(debugger.mean_coalescence_time(
            lineages, steps=STEPS, rtol=0.0005), 2),
        "median": round(float(np.interp(0.5, survival[::-1], STEPS[::-1])), 2),
        "cdf_at_2000": round(1 - float(survival[np.searchsorted(STEPS, TIME)]), 7),
        "initial_rate": float(rate[0]),
    }


def demo():
    rows = []
    for migration in (0.00001, 0.001):
        debugger = msprime.Demography.island_model([N, N], migration).debug()
        for pair, lineages in (("same", {0: 2}), ("different", {0: 1, 1: 1})):
            rows.append({"pair": pair, "migration": migration,
                         **summarize(debugger, lineages)})
    isolated = msprime.Demography.island_model([N, N], 0).debug()
    rows.append({"pair": "same", "migration": 0.0,
                 **summarize(isolated, {0: 2})})
    return rows


if __name__ == "__main__":
    print(json.dumps(demo(), indent=2, sort_keys=True))
