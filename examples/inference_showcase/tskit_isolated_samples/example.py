"""Compare tskit's site diversity with explicit called-pair diversity."""
import platform
import numpy as np
import tskit


def fixture(isolated_mutation=False):
    """Three sampled haploids; C has no edge at the sole site."""
    tables = tskit.TableCollection(sequence_length=100)
    a, b, c = [tables.nodes.add_row(flags=tskit.NODE_IS_SAMPLE, time=0)
               for _ in range(3)]
    root = tables.nodes.add_row(time=5)
    for child in (a, b):
        tables.edges.add_row(0, 100, parent=root, child=child)
    site = tables.sites.add_row(50, ancestral_state="A")
    tables.mutations.add_row(site=site, node=a, derived_state="G")
    if isolated_mutation:
        tables.mutations.add_row(site=site, node=c, derived_state="G")
    tables.sort()
    return tables.tree_sequence()


def called_pair_diversity(genotypes):
    """Differences per distinct called pair at one site; no pairs -> NaN."""
    calls = np.asarray(genotypes)
    calls = calls[calls != tskit.MISSING_DATA]
    if len(calls) < 2:
        return float("nan")
    i, j = np.triu_indices(len(calls), 1)
    return float(np.mean(calls[i] != calls[j]))


def compare(ts):
    default = next(ts.variants()).genotypes.copy()
    filled = next(ts.variants(isolated_as_missing=False)).genotypes.copy()
    return dict(default=default.tolist(), filled=filled.tolist(),
                site=float(ts.diversity(span_normalise=False)),
                called=called_pair_diversity(default),
                connected=float(ts.diversity(sample_sets=[[0, 1]],
                                             span_normalise=False)[0]))


if __name__ == "__main__":
    print(f"Python {platform.python_version()}, tskit {tskit.__version__}, NumPy {np.__version__}")
    for label, explicit in [("isolated without mutation", False),
                            ("isolated with mutation", True)]:
        result = compare(fixture(explicit))
        print(label)
        print(f"  genotypes missing={result['default']} filled={result['filled']}")
        print(f"  site diversity={result['site']:.6f} called pairs={result['called']:.6f} "
              f"connected A+B={result['connected']:.6f}")
