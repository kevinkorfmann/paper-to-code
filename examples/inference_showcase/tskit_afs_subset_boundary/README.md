# A subset spectrum is not the spectrum of a pruned tree sequence

Run with Python 3.12 and tskit 1.0.3:

```sh
python demo.py
python -m unittest -v
```

The example builds a deterministic genealogy with six contemporaneous haploid
samples, in groups A and B of three each. Each site is biallelic with a known
ancestral state. Derived G occurs in all three A samples at site one, in one B
sample at site two, and in all six samples at site three. There is no randomness.

The polarized site allele-frequency spectrum (AFS) counts segregating derived
alleles once per site here, indexed by copy count, without span normalization.
tskit determines which alleles are polymorphic across all samples in the
supplied tree sequence. On the full tree sequence, the A-only copy counts are
3 and 0, so its bins are [1, 0, 0, 1]. After simplifying to A, neither site is
variable among the remaining samples. All bins are zero. The site fixed across
all six samples never enters either spectrum. The joint A/B spectrum retains
the two globally polymorphic sites in bins (3, 0) and (0, 1).

This is a property of the estimator and data representation, not evidence of
population fixation, selection, or demographic history. Real data may have
missing calls or uncertain polarization. If comparing marginal spectra,
explicitly choose whether endpoints should include alleles polymorphic only
in a wider sample panel.

[tskit allele-frequency spectrum API](https://tskit.dev/tskit/docs/stable/python-api.html#tskit.TreeSequence.allele_frequency_spectrum)
