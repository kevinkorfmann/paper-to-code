"""Minimum allele changes on a supplied synthetic quartet."""
import json
import tskit

ALLELES = ("A", "G")
CASES = [
    ("clade_root_A", [1, 1, 0, 0], "A"),
    ("clade_root_G", [1, 1, 0, 0], "G"),
    ("split_carriers", [1, 0, 1, 0], "A"),
    ("split_with_missing", [1, -1, 1, -1], "A"),
]


def quartet():
    ts = tskit.TableCollection(1)
    for _ in range(4):
        ts.nodes.add_row(flags=tskit.NODE_IS_SAMPLE, time=0)
    for time in (1, 1, 2):
        ts.nodes.add_row(time=time)
    for parent, child in ((4, 0), (4, 1), (5, 2), (5, 3), (6, 4), (6, 5)):
        ts.edges.add_row(0, 1, parent, child)
    ts.sort()
    return ts.tree_sequence()


def map_case(genotypes, root):
    ts = quartet()
    ancestral, changes = ts.first().map_mutations(genotypes, ALLELES,
                                                 ancestral_state=root)
    tables = ts.dump_tables()
    site = tables.sites.add_row(0, ancestral)
    for m in changes:
        tables.mutations.add_row(site=site, node=m.node,
                                 derived_state=m.derived_state, parent=m.parent)
    v = next(tables.tree_sequence().variants(alleles=ALLELES))
    return dict(ancestral=ancestral,
                changes=[[int(m.node), m.derived_state] for m in changes],
                reconstructed=[v.alleles[i] for i in v.genotypes])


if __name__ == "__main__":
    print(json.dumps({name: map_case(g, root) for name, g, root in CASES},
                     sort_keys=True, indent=2))
