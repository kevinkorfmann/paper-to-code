"""Compare diploid and allele-count Fst when genotype pairing changes."""
import argparse
import json
import platform
from pathlib import Path

import allel
import numpy as np


def estimate(heterozygotes):
    # Both panels have 4 alt copies in A and 12 in B among 16 copies each.
    if heterozygotes:
        a = [(0, 0)] * 4 + [(0, 1)] * 4
        b = [(1, 1)] * 4 + [(0, 1)] * 4
    else:
        a = [(0, 0)] * 6 + [(1, 1)] * 2
        b = [(1, 1)] * 6 + [(0, 0)] * 2
    g = allel.GenotypeArray([a + b])
    groups = [list(range(8)), list(range(8, 16))]
    counts = [g.count_alleles(subpop=group) for group in groups]
    va, vb, vc = allel.weir_cockerham_fst(g, groups)
    num, den = allel.hudson_fst(*counts)
    return {
        "allele_counts": [ac[0].tolist() for ac in counts],
        "heterozygotes": [int(g[:, group].count_het()) for group in groups],
        "wc_components_per_allele": np.stack([va[0], vb[0], vc[0]]),
        "weir_cockerham_fst": float(va.sum() / (va + vb + vc).sum()),
        "hudson_fst": float(num[0] / den[0]),
    }


def render():
    panels = {}
    for key, enabled in (("four_het_per_pop", True), ("zero_het_per_pop", False)):
        row = estimate(enabled)
        row["wc_components_per_allele"] = row["wc_components_per_allele"].round(9).tolist()
        for stat in ("weir_cockerham_fst", "hudson_fst"):
            row[stat] = round(row[stat], 9)
        panels[key] = row
    return json.dumps(
        {"python": platform.python_version(), "scikit_allel": allel.__version__,
         "numpy": np.__version__, "seed": None, "panels": panels},
        indent=2, sort_keys=True, allow_nan=False,
    ) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-sample", action="store_true")
    args = parser.parse_args()
    output = render()
    if args.check_sample:
        if output.encode() != Path(__file__).with_name("sample_output.json").read_bytes():
            raise SystemExit("output differs from sample_output.json")
    else:
        print(output, end="")
