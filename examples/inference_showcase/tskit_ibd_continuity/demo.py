"""Show when a tskit IBD breakpoint is an edge-table artifact."""
import sys
import tskit


def trees(split_path=False):
    tabs = tskit.TableCollection(20)
    a, b = [tabs.nodes.add_row(flags=tskit.NODE_IS_SAMPLE, time=0) for _ in range(2)]
    x, y = [tabs.nodes.add_row(time=1) for _ in range(2)]
    root = tabs.nodes.add_row(time=2)
    tabs.edges.add_row(0, 20, root, b)
    for left, right, parent in [(0, 10, x), (10, 20, y if split_path else x)]:
        tabs.edges.add_row(left, right, parent, a)
        tabs.edges.add_row(left, right, root, parent)
    tabs.sort()
    return tabs, (a, b)


def spans(tabs, pair, minimum=0):
    ts = tabs.tree_sequence()
    out = ts.ibd_segments(within=pair, min_span=minimum, store_pairs=True, store_segments=True)
    return sorted((int(seg.left), int(seg.right), seg.node)
                  for seg in out[pair]) if pair in out else []


def main():
    print(f"Python {sys.version.split()[0]}, tskit {tskit.__version__}; deterministic")
    for label, change in [("redundant edges", False), ("different parents", True)]:
        tabs, pair = trees(change)
        print(f"{label}: raw={spans(tabs, pair)}")
        tabs.edges.squash()
        print(f"  squashed={spans(tabs, pair)}; min_span=15: {spans(tabs, pair, 15)}")


if __name__ == "__main__":
    main()
