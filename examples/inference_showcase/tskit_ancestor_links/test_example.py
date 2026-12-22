import unittest

from example import A, B, direct_sample_span, links, make_ts, total_inherited_span


class LinkTest(unittest.TestCase):
    def setUp(self):
        self.ts = make_ts()

    def test_only_older_ancestor(self):
        self.assertEqual(links(self.ts, [B]), [(B, 0, 0, 100), (B, 1, 0, 100)])

    def test_two_listed_ancestors(self):
        self.assertEqual(links(self.ts, [A, B]), [
            (A, 0, 0, 60), (A, 1, 0, 60),
            (B, 0, 60, 100), (B, 1, 60, 100), (B, A, 0, 60),
        ])

    def test_direct_spans_depend_on_list(self):
        self.assertEqual(direct_sample_span(links(self.ts, [B]), B), 200)
        self.assertEqual(direct_sample_span(links(self.ts, [A, B]), B), 80)
        self.assertEqual(direct_sample_span(links(self.ts, [A, B]), A), 120)

    def test_total_sample_span(self):
        self.assertEqual(total_inherited_span(self.ts, B), 200)
        self.assertEqual(total_inherited_span(self.ts, A), 120)

    def test_ancestor_order_invariant(self):
        self.assertEqual(links(self.ts, [A, B]), links(self.ts, [B, A]))


if __name__ == "__main__":
    unittest.main()
