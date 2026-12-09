"""Site relatedness depends on its reference sets, not just the pair."""
import argparse
from fractions import Fraction
import sys
import unittest

import tskit


def fixture():
    tables = tskit.TableCollection(10)
    tips = [tables.nodes.add_row(flags=tskit.NODE_IS_SAMPLE, time=0) for _ in range(10)]
    derived = tables.nodes.add_row(time=1)
    root = tables.nodes.add_row(time=2)
    carriers = {0, 1, 2, 4, 5}
    for tip in tips:
        tables.edges.add_row(0, 10, derived if tip in carriers else root, tip)
    tables.edges.add_row(0, 10, root, derived)
    site = tables.sites.add_row(5, ancestral_state="A")
    tables.mutations.add_row(site, derived, derived_state="G")
    tables.sort()
    return tables.tree_sequence(), [tips[:4], tips[4:8], tips[8:]]


def relatedness(ts, panels, *, centre=True, polarised=True):
    return float(ts.genetic_relatedness(
        panels, indexes=[(0, 1)], mode="site", polarised=polarised,
        proportion=False, span_normalise=False, centre=centre,
    )[0])


def report():
    ts, panels = fixture()
    print("reference_sets\tcentred_A_B\tuncentred_A_B")
    for labels, reference in [("A,B", panels[:2]), ("A,B,C", panels)]:
        print(f"{labels}\t{relatedness(ts, reference):+.6f}\t"
              f"{relatedness(ts, reference, centre=False):.6f}")


class Checks(unittest.TestCase):
    def setUp(self):
        self.ts, self.panels = fixture()

    def frequencies(self, panels):
        calls = self.ts.genotype_matrix()[0]
        return [Fraction(sum(int(calls[i]) for i in g), len(g)) for g in panels]

    def test_exact_input(self):
        self.assertEqual(self.frequencies(self.panels), [Fraction(3, 4), Fraction(1, 2), 0])
        self.assertEqual([len(g) for g in self.panels], [4, 4, 2])

    def test_centred_matches_reference_set_oracle(self):
        for panels, exact in [(self.panels[:2], Fraction(-1, 64)),
                              (self.panels, Fraction(1, 36))]:
            p = self.frequencies(panels)
            mean = sum(p) / len(p)
            self.assertEqual((p[0] - mean) * (p[1] - mean), exact)
            self.assertAlmostEqual(relatedness(self.ts, panels), float(exact))

    def test_not_centred_on_pooled_tips(self):
        freq = self.frequencies(self.panels)
        pooled = sum(len(g) * p for g, p in zip(self.panels, freq)) / self.ts.num_samples
        self.assertEqual(pooled, Fraction(1, 2))
        self.assertNotEqual(relatedness(self.ts, self.panels), 0)

    def test_uncentred_derived_sharing_is_unchanged(self):
        for panels in (self.panels[:2], self.panels):
            self.assertAlmostEqual(relatedness(self.ts, panels, centre=False), 3 / 8)

    def test_unpolarised_doubles_the_centred_biallelic_value(self):
        for panels in (self.panels[:2], self.panels):
            self.assertAlmostEqual(
                relatedness(self.ts, panels, polarised=False), 2 * relatedness(self.ts, panels)
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="run verification tests")
    if parser.parse_args().test:
        unittest.main(argv=[sys.argv[0]], verbosity=2)
    else:
        report()
