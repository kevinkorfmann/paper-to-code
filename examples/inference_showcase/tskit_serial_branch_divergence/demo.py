"""Measure branch divergence for contemporaneous and serial samples."""
import json
import tskit


def make_sequence(older_age):
    tables = tskit.TableCollection(sequence_length=100)
    tables.time_units = "generations"
    for age in (0, older_age):
        tables.nodes.add_row(time=age, flags=tskit.NODE_IS_SAMPLE)
    for left, right, age in ((0, 25, 100), (25, 100, 300)):
        parent = tables.nodes.add_row(time=age)
        for sample in (0, 1):
            tables.edges.add_row(left, right, parent, sample)
    tables.sort()
    return tables.tree_sequence()


def summarize(ts):
    opts = dict(sample_sets=[[0], [1]], indexes=[(0, 1)], mode="branch")
    regional = ts.divergence(windows=[0, 25, 100], **opts)[:, 0]
    genome = float(ts.divergence(**opts)[0])
    ages = float(sum(ts.node(u).time for u in (0, 1)))
    return {
        "sample_age_sum": ages,
        "window_branch_divergence": regional.tolist(),
        "span_mean_branch_divergence": genome,
        "span_mean_tmrca": (genome + ages) / 2,
    }


def results():
    return {str(age): summarize(make_sequence(age)) for age in (0, 80)}


if __name__ == "__main__":
    print(json.dumps(results(), indent=2))
