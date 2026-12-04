"""Cross-set divergence can include a self-pair when groups overlap."""
import json
import tskit


def fixture():
    tables = tskit.TableCollection(sequence_length=10)
    a, b, c = [tables.nodes.add_row(flags=tskit.NODE_IS_SAMPLE, time=0)
               for _ in range(3)]
    root = tables.nodes.add_row(time=1)
    for leaf in (a, b, c):
        tables.edges.add_row(0, 10, root, leaf)
    site = tables.sites.add_row(5, "A")
    for leaf in (b, c):
        tables.mutations.add_row(site, leaf, "G")
    tables.sort()
    return tables.tree_sequence()


def cross(ts, groups):
    return float(ts.divergence(sample_sets=groups,
                               indexes=[(0, 1)], span_normalise=False)[0])


def run():
    ts = fixture()
    calls = ts.genotype_matrix()[0]
    pairs = [(i, j) for i in [0, 1] for j in [1, 2]]
    distinct = [(i, j) for i, j in pairs if i != j]
    return {
        "cross_overlapping": cross(ts, [[0, 1], [1, 2]]),
        "cross_identical_duplicates_in_two_sets": cross(ts, [[0, 1], [0, 1]]),
        "cross_distinct_pairs_only": float(sum(calls[i] != calls[j]
                                              for i, j in distinct) / len(distinct)),
        "within_one_set": float(ts.divergence(sample_sets=[[0, 1]],
                                              indexes=[(0, 0)],
                                              span_normalise=False)[0]),
    }


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, indent=2))
