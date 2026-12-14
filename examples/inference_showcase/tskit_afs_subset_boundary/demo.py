"""Show how a tskit AFS subset differs from an A-only tree sequence."""
import sys
import tskit


def trees():
    tables = tskit.TableCollection(3)
    tips = [tables.nodes.add_row(flags=tskit.NODE_IS_SAMPLE, time=0)
            for _ in range(6)]
    a_root = tables.nodes.add_row(time=1)
    root = tables.nodes.add_row(time=2)
    for tip in tips[:3]:
        tables.edges.add_row(0, 3, a_root, tip)
    for child in [a_root, *tips[3:]]:
        tables.edges.add_row(0, 3, root, child)
    for pos, carrier in enumerate([a_root, tips[3], root]):
        site = tables.sites.add_row(pos + 0.5, 'A')
        tables.mutations.add_row(site, carrier, 'G')
    tables.sort()
    return tables.tree_sequence(), tips[:3], tips[3:]


def afs(ts, sets):
    return ts.allele_frequency_spectrum(
        sets, mode='site', polarised=True, span_normalise=False
    ).astype(int)


def main():
    ts, a, b = trees()
    only_a = ts.simplify(a)
    print(f'Python {sys.version.split()[0]}, tskit {tskit.__version__}; deterministic')
    print(f'A within full tree sequence: {afs(ts, [a]).tolist()}')
    print(f'A after simplify to A only: {afs(only_a, [only_a.samples()]).tolist()}')
    joint = afs(ts, [a, b])
    print(f'Joint nonzero bins (A count, B count, sites): '
          f'{[(i, j, int(joint[i, j])) for i in range(4) for j in range(4) if joint[i, j]]}')


if __name__ == '__main__':
    main()
