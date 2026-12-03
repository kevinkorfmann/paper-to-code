"""One physical multiallelic site can contribute two to tskit's S."""
import tskit

WINDOWS = [0, 10, 20, 30]


def fixture():
    tables = tskit.TableCollection(sequence_length=30)
    leaves = [tables.nodes.add_row(flags=tskit.NODE_IS_SAMPLE, time=0)
              for _ in range(6)]
    clades = [tables.nodes.add_row(time=1) for _ in range(3)]
    root = tables.nodes.add_row(time=2)
    for i, parent in enumerate(clades):
        tables.edges.add_row(0, 30, root, parent)
        for child in leaves[2*i:2*i+2]:
            tables.edges.add_row(0, 30, parent, child)
    biallelic = tables.sites.add_row(5, "A")
    triallelic = tables.sites.add_row(15, "A")
    for site in (biallelic, triallelic):
        tables.mutations.add_row(site, clades[1], "C")
    tables.mutations.add_row(triallelic, clades[2], "G")
    tables.sort()
    return tables.tree_sequence()


def summarize(ts):
    physical = [0, 0, 0]
    for v in ts.variants():
        if len(set(v.genotypes)) > 1:
            physical[int(v.site.position // 10)] += 1
    s = ts.segregating_sites(windows=WINDOWS, span_normalise=False)
    pi = ts.diversity(windows=WINDOWS, span_normalise=False)
    d = ts.Tajimas_D(windows=WINDOWS)
    return list(zip(physical, s, pi, d))


if __name__ == "__main__":
    print("window\tpolymorphic_positions\ttskit_S\tpairwise_differences\tTajimas_D")
    for i, (positions, s, pi, d) in enumerate(summarize(fixture())):
        print(f"{WINDOWS[i]}-{WINDOWS[i+1]}\t{positions}\t{s:.0f}\t{pi:.6f}\t{d:.6f}")
