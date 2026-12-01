import unittest

import demo


class LdTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = demo.report()["cases"]

    def test_same_founder_ld(self):
        for row in self.rows.values():
            self.assertEqual(row["mean_D"][0], 0.25)

    def test_first_meiosis_closed_form(self):
        self.assertEqual(demo.first_meiosis_ld(False, 0.25), 0.125)
        self.assertAlmostEqual(demo.first_meiosis_ld(True, 0.25), 0.187186, places=6)
        for row in self.rows.values():
            self.assertAlmostEqual(row["mean_D"][1], row["first_meiosis_gamete_D"],
                                   delta=0.005)

    def test_pairing_changes_first_generation(self):
        a = self.rows["all_heterozygotes_r0.25"]["mean_D"]
        b = self.rows["random_r0.25"]["mean_D"]
        self.assertGreater(b[1] - a[1], 0.05)
        for series in (a, b):
            for x, y in zip(series[1:], series[2:]):
                self.assertAlmostEqual(y / x, 0.75, delta=0.07)

    def test_no_recombination_control(self):
        self.assertGreater(self.rows["all_heterozygotes_r0"]["mean_D"][-1], 0.23)
