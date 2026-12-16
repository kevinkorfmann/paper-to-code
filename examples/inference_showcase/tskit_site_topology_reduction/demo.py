"""Preserving SNP trees need not preserve span-weighted branch diversity."""
import tskit


def fixture():
    tables = tskit.TableCollection(sequence_length=30)
    tables.time_units = "generations"
    samples = [tables.nodes.add_row(flags=tskit.NODE_IS_SAMPLE, time=0)
               for _ in range(2)]
    for left, right, age in [(0, 10, 1), (10, 20, 9), (20, 30, 3)]:
        root = tables.nodes.add_row(time=age)
        for child in samples:
            tables.edges.add_row(left, right, root, child)
    for position in (5, 25):
        site = tables.sites.add_row(position, ancestral_state="0")
        tables.mutations.add_row(site, samples[0], derived_state="1")
    tables.sort()
    return tables.tree_sequence()


def intervals(ts):
    return [(int(tree.interval.left), int(tree.interval.right),
             int(tree.time(tree.root))) for tree in ts.trees()]


def main():
    full = fixture()
    reduced = full.simplify(reduce_to_site_topology=True)
    for name, ts in [("Full", full), ("Site topology", reduced)]:
        print(f"{name} intervals (left, right, root age): {intervals(ts)}")
        print(f"{name} branch diversity: {ts.diversity(mode='branch'):.6f}")
        print(f"{name} site diversity:   {ts.diversity(mode='site'):.6f}")


if __name__ == "__main__":
    main()
