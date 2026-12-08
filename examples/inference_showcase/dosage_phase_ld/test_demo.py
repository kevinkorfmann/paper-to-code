import unittest
from collections import Counter

import numpy as np

from examples.inference_showcase.dosage_phase_ld.demo import measure, panel


class PhaseTest(unittest.TestCase):
    def test_identical_dosages(self):
        for n in range(3):
            np.testing.assert_array_equal(
                panel(n).sum(axis=1).T, [[0, 2, 1, 1], [0, 2, 1, 1]]
            )

    def test_dosage_ld_identical(self):
        for n in range(3):
            self.assertAlmostEqual(measure(panel(n))[0], 1, places=6)

    def test_phased_ld_from_haplotype_counts(self):
        for n in range(3):
            both = Counter(map(tuple, panel(n).reshape(-1, 2)))
            self.assertEqual([both[k] for k in [(0, 0), (1, 1), (0, 1), (1, 0)]],
                             [4 - n, 4 - n, n, n])
            # Both alternate frequencies are 1/2, so f11 determines r.
            expected = (both[(1, 1)] / 8 - 1 / 4) / (1 / 4)
            self.assertAlmostEqual(measure(panel(n))[1], expected)

    def test_copy_labels_do_not_matter(self):
        for n in range(3):
            np.testing.assert_allclose(measure(panel(n)), measure(panel(n)[:, ::-1]))


if __name__ == "__main__":
    unittest.main()
