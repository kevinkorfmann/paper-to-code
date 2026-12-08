import random
import unittest
from unittest.mock import Mock

from .demo import SHORTLISTS, compile_tables, compiled, direct, fixture, local, pair, weight


class PrefixTests(unittest.TestCase):
    def test_same_predecessor_different_verb(self):
        tables = compile_tables(SHORTLISTS, local, pair)
        plural = compiled(SHORTLISTS, fixture("plural"), *tables)
        singular = compiled(SHORTLISTS, fixture("singular"), *tables)
        self.assertEqual(plural[0], (0, 0, 0, 1))
        self.assertEqual(singular[0], (0, 1, 0, 0))
        self.assertEqual(plural[1][-1], (1., 2.))
        self.assertEqual(singular[1][-1], (3., 0.))

    def test_local_only_cannot_distinguish_verb_choices(self):
        for number in ("plural", "singular"):
            slots, rows = direct(SHORTLISTS, fixture(number), local, lambda *args: (0., 0.))
            self.assertEqual(slots[-1], 0)
            self.assertEqual(rows[-1], (1., 0.))

    def test_nonzero_anchor_and_unit_null_slot(self):
        def interact(i, token, j, prev):
            return 2.0, 3.0
        lists = (("a",), ("b",), ("c",))
        unary = ((0.,), (0.,), (0.,))
        slots, scores = compiled(lists, unary, *compile_tables(lists, lambda *x: 0., interact))
        self.assertEqual(slots, (0, 0, 0))
        self.assertEqual(scores[0], (0.,))
        a = weight(2.)
        self.assertAlmostEqual(scores[-1][0], 3 * a / (1 + a))

    def test_walk_does_not_evaluate_pair_functions(self):
        interaction = Mock(side_effect=pair)
        compatibility = Mock(side_effect=local)
        tables = compile_tables(SHORTLISTS, compatibility, interaction)
        self.assertGreater(interaction.call_count, 0)
        interaction.reset_mock()
        compatibility.reset_mock()
        compiled(SHORTLISTS, fixture("plural"), *tables)
        interaction.assert_not_called()
        compatibility.assert_not_called()

    def test_direct_and_compiled_match_on_64_blocks(self):
        rng = random.Random(237)
        lists = (("a",), ("b", "c"), ("d",), ("e", "f", "g"), ("h", "i"))
        for _ in range(64):
            u = tuple(tuple(rng.uniform(-2, 2) for _ in row) for row in lists)
            l = {(i, t, v): rng.uniform(-1, 1) for i in range(1, len(lists))
                 for t in lists[i] for v in lists[i - 1]}
            p = {(i, t, j, v): (rng.uniform(-20, 20), rng.uniform(-3, 3))
                 for i in range(1, len(lists)) for t in lists[i]
                 for j in range(i - 1) for v in lists[j]}
            score_local = lambda *key: l[key]
            score_pair = lambda *key: p[key]
            expected = direct(lists, u, score_local, score_pair)
            actual = compiled(lists, u, *compile_tables(lists, score_local, score_pair))
            self.assertEqual(actual[0], expected[0])
            for ar, er in zip(actual[1], expected[1]):
                for a, e in zip(ar, er):
                    self.assertAlmostEqual(a, e, places=12)

    def test_first_slot_wins_exact_ties(self):
        u = tuple(tuple(0. for _ in row) for row in SHORTLISTS)
        tables = compile_tables(SHORTLISTS, lambda *x: 0., lambda *x: (0., 0.))
        self.assertEqual(compiled(SHORTLISTS, u, *tables)[0], (0, 0, 0, 0))
