"""Same branch diversity, different nucleotide diversity under JC69."""
import json
import math
import platform

import msprime
import numpy as np
import tskit


def build(times, span):
    tables = tskit.TableCollection(sequence_length=len(times) * span)
    a = tables.nodes.add_row(flags=tskit.NODE_IS_SAMPLE)
    b = tables.nodes.add_row(flags=tskit.NODE_IS_SAMPLE)
    for i, time in enumerate(times):
        root = tables.nodes.add_row(time=time)
        for child in (a, b):
            tables.edges.add_row(i * span, (i + 1) * span, root, child)
    tables.sort()
    return tables.tree_sequence()


def jc69(time, rate):
    return -0.75 * math.expm1(-8 * rate * time / 3)


def simulate(times, span, rate, seed):
    tree = build(times, span)
    mutated = msprime.sim_mutations(
        tree, rate=rate, model=msprime.JC69(), discrete_genome=True, random_seed=seed
    )
    return {
        "seed": seed,
        "branch_diversity_generations": tree.diversity(mode="branch"),
        "site_diversity_simulated": mutated.diversity(),
        "site_diversity_expected": sum(jc69(t, rate) for t in times) / len(times),
        "infinite_sites_linear_prediction": rate * tree.diversity(mode="branch"),
    }


def main():
    span = 50000
    rate = 0.5
    output = {
        "versions": {
            "python": platform.python_version(),
            "msprime": msprime.__version__,
            "tskit": tskit.__version__,
            "numpy": np.__version__,
        },
        "sites_per_block": span,
        "mutation_rate_per_site_per_generation": rate,
        "uniform": simulate([1, 1], span, rate, 71027),
        "heterogeneous": simulate([0.25, 1.75], span, rate, 71028),
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
