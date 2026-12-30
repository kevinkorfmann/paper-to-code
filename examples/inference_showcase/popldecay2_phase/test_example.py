from pathlib import Path
import tempfile
import unittest
import example


class PhaseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.observed = example.run()

    def test_equal_dosages(self):
        self.assertEqual(example.dosages(example.COUPLED), (0,2,1,1,1,1))
        self.assertEqual(example.dosages(example.COUPLED), example.dosages(example.SWAPPED))

    def test_haplotype_counts(self):
        self.assertEqual(example.hap_counts(example.COUPLED, example.COUPLED), (6,0,0,6))
        self.assertEqual(example.hap_counts(example.COUPLED, example.SWAPPED), (3,3,3,3))

    def test_exact_oracle(self):
        self.assertEqual(example.exact_r2((6,0,0,6)), 1)
        self.assertEqual(example.exact_r2((3,3,3,3)), 0)

    def test_bed_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            p, q = Path(tmp)/'a', Path(tmp)/'b'
            example.write_bed(p, example.COUPLED, example.COUPLED)
            example.write_bed(q, example.COUPLED, example.SWAPPED)
            # Two sites, each 6 diploids: 2 bytes/site, padding = zero.
            self.assertEqual(p.with_suffix('.bed').read_bytes(), bytes.fromhex('6c1b01ac0aac0a'))
            self.assertEqual(p.with_suffix('.bed').read_bytes(), q.with_suffix('.bed').read_bytes())

    def test_phased_tool_agrees(self):
        self.assertEqual(self.observed['coupled'], 1.0)
        self.assertEqual(self.observed['swapped'], 0.0)

    def test_unphased_tool_invariant(self):
        self.assertEqual(self.observed['unphased'], 1.0)
        self.assertEqual(self.observed['bed_coupled'], self.observed['unphased'])
        self.assertEqual(self.observed['bed_swapped'], self.observed['bed_coupled'])


if __name__ == '__main__':
    unittest.main()
