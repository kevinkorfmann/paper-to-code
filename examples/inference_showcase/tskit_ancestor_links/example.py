"""Nearest listed ancestors versus total inherited span in tskit."""
import tskit

SAMPLES = [0, 1]
A, B = 2, 3


def make_ts():
    tables = tskit.TableCollection(sequence_length=100)
    for _ in SAMPLES:
        tables.nodes.add_row(flags=tskit.NODE_IS_SAMPLE, time=0)
    tables.nodes.add_row(time=2)  # A, younger listed ancestor
    tables.nodes.add_row(time=4)  # B, older listed ancestor
    for s in SAMPLES:
        tables.edges.add_row(0, 60, A, s)
        tables.edges.add_row(60, 100, B, s)
    tables.edges.add_row(0, 60, B, A)
    tables.sort()
    return tables.tree_sequence()


def links(ts, ancestors):
    return sorted(
        (int(e.parent), int(e.child), int(e.left), int(e.right))
        for e in ts.link_ancestors(samples=SAMPLES, ancestors=ancestors)
    )


def direct_sample_span(edges, ancestor):
    return sum(r - l for p, c, l, r in edges if p == ancestor and c in SAMPLES)


def total_inherited_span(ts, ancestor):
    """Count each modern sample's inherited bases on the supplied trees."""
    return sum(
        tree.span * sum(tree.is_descendant(s, ancestor) for s in SAMPLES)
        for tree in ts.trees()
    )


def main():
    ts = make_ts()
    for ancestors in ([B], [A, B]):
        edges = links(ts, ancestors)
        print(f"listed={ancestors}")
        print(f"links (parent, child, left, right)={edges}")
        print(f"B direct-to-sample span={direct_sample_span(edges, B)}")
    print(f"B total inherited span={int(total_inherited_span(ts, B))}")
    print(f"A total inherited span={int(total_inherited_span(ts, A))}")


if __name__ == "__main__":
    main()
