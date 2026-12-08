"""Measure dosage and phased allele correlations on deterministic diploids."""
import allel
import numpy as np


def panel(repulsion_count):
    """Return axes (individual, parental copy, site), with complete calls."""
    if repulsion_count not in (0, 1, 2):
        raise ValueError("repulsion_count must be 0, 1, or 2")
    coupling = [(0, 0), (1, 1)]
    repulsion = [(0, 1), (1, 0)]
    return np.array(
        [[(0, 0)] * 2, [(1, 1)] * 2]
        + [coupling] * (2 - repulsion_count)
        + [repulsion] * repulsion_count,
        dtype=np.int8,
    )


def measure(phased):
    dosage = phased.sum(axis=1, dtype=np.int8).T
    phased_r = np.corrcoef(phased.reshape(-1, 2), rowvar=False)[0, 1]
    return np.asarray(allel.rogers_huff_r(dosage)).item(), float(phased_r)


def main():
    print("repulsion_diplotypes\tdosage_r2\tphased_r2")
    for n in range(3):
        dosage_r, phased_r = measure(panel(n))
        print(f"{n}\t{dosage_r**2:.2f}\t{phased_r**2:.2f}")


if __name__ == "__main__":
    main()
