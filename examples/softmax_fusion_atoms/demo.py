"""Cartesian fusion of the coordinate heads in Usami et al., section III."""
import itertools
import json
import math
import random


def sigmoid(q):
    if q >= 0:
        return 1.0 / (1.0 + math.exp(-q))
    z = math.exp(q)
    return z / (1.0 + z)


def coordinate_readout(query):
    return math.fsum(map(sigmoid, query))


def cube_readout(query):
    """One explicit fixed-key head; values are the key's Hamming weight."""
    if not 1 <= len(query) <= 12 or not all(map(math.isfinite, query)):
        raise ValueError("Use 1–12 finite coordinates in this exponential toy")
    atoms = [(math.fsum(q for q, bit in zip(query, key) if bit), sum(key))
             for key in itertools.product((0, 1), repeat=len(query))]
    peak = max(logit for logit, _ in atoms)
    weighted = [(math.exp(logit - peak), val) for logit, val in atoms]
    return (math.fsum(w * v for w, v in weighted) /
            math.fsum(w for w, _ in weighted), len(atoms))


def grouped_readout(query, group_width):
    if not query or not 1 <= group_width <= len(query):
        raise ValueError("Provide a query and a width between 1 and its dimension")
    outputs = [cube_readout(query[i:i+group_width])
               for i in range(0, len(query), group_width)]
    return math.fsum(x for x, _ in outputs), sum(n for _, n in outputs)


def main():
    seed = 61043
    rng = random.Random(seed)
    queries = [[rng.uniform(-8, 8) for _ in range(6)] for _ in range(64)]
    probe = [4., 4., 4., -3., -3., 0.]
    sample = {
        "seed": seed,
        "query_count": len(queries),
        "dimension": len(probe),
        "probe": probe,
        "coordinate_output": round(coordinate_readout(probe), 9),
        "outputs": {},
    }
    for width in (1, 2, 3, 6):
        output, atoms = grouped_readout(probe, width)
        error = max(abs(grouped_readout(q, width)[0] - coordinate_readout(q))
                    for q in queries)
        sample["outputs"][str(width)] = {
            "normalizers": math.ceil(len(probe)/width), "atom_terms": atoms,
            "probe_output": round(output, 9), "all_query_errors_below_1e-12": error < 1e-12,
        }
    print(json.dumps(sample, indent=2))


if __name__ == "__main__":
    main()
