import unittest

import numpy as np

from .demo import estimate


class GenotypePairingTest(unittest.TestCase):
    def test_counts_hold_while_heterozygosity_changes(self):
        for flag, counts in ((True, [4, 4]), (False, [0, 0])):
            panel = estimate(flag)
            self.assertEqual(panel["allele_counts"], [[12, 4], [4, 12]])
            self.assertEqual(panel["heterozygotes"], counts)

    def test_hudson_uses_only_counts(self):
        # ((.25 - .75)^2 - 2 * .1875 / 15) / (.25^2 + .75^2).
        for flag in (True, False):
            self.assertAlmostEqual(estimate(flag)["hudson_fst"], 9 / 25)

    def test_weir_cockerham_matches_hand_components(self):
        # Equal samples n=8: pbar=1/2, s^2=1/8, n_c=8.
        # Eq. 1 with observed mean heterozygote proportions 1/2 versus 0.
        for flag, expected, ratio in (
            (True, [13/112, -3/56, 1/4], 13/35),
            (False, [11/112, 3/14, 0], 11/35),
        ):
            panel = estimate(flag)
            np.testing.assert_allclose(
                panel["wc_components_per_allele"], np.repeat(np.array(expected)[:, None], 2, axis=1)
            )
            self.assertAlmostEqual(panel["weir_cockerham_fst"], ratio)
