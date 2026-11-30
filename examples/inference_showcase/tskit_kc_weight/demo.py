"""Construct three rooted trees and compare them with tskit."""
import json
import tskit


def make_tree(pairing, root_time, child_time=1):
    tables = tskit.TableCollection(sequence_length=1)
    for _ in range(4):
        tables.nodes.add_row(flags=tskit.NODE_IS_SAMPLE, time=0)
    for pair in pairing:
        parent = tables.nodes.add_row(time=child_time)
        for child in pair:
            tables.edges.add_row(0, 1, parent, child)
    root = tables.nodes.add_row(time=root_time)
    for child in (4, 5):
        tables.edges.add_row(0, 1, root, child)
    tables.sort()
    return tables.tree_sequence().first(sample_lists=True)


def results():
    ab_cd = ((0, 1), (2, 3))
    reference = make_tree(ab_cd, 2)
    candidates = {"same_split_older_root": make_tree(ab_cd, 20),
                  "different_split_same_ages": make_tree(((0, 2), (1, 3)), 2)}
    return {str(w): {label: round(reference.kc_distance(tree, lambda_=w), 6)
                     for label, tree in candidates.items()} for w in (0.0, 0.1, 1.0)}


if __name__ == "__main__":
    print(json.dumps(results(), indent=2))
