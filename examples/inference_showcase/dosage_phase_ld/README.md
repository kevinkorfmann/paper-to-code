# The same dosage matrix can hide different haplotype LD

Two synthetic biallelic SNPs in four diploid individuals have identical
alternate-allele dosages at both sites: `[0, 2, 1, 1]`. The two double
heterozygotes can each carry `00/11` (coupling) or `01/10` (repulsion).
Change only their phase. The Rogers–Huff estimator in scikit-allel sees
the same input each time, so its squared dosage correlation remains 1.
The squared correlation across the eight known haplotypes drops from
1 to 0.25 to 0. When both double heterozygotes are in repulsion, all four
haplotypes occur twice.

The target is allelic correlation on gametes. The estimator substitutes
correlation of diploid allele counts, which estimates that target
under assumptions about how haplotypes pair (see the paper). The
constructed configurations are not independent population samples;
this is a finite-sample ambiguity, not a population bias estimate,
a recombination-rate estimate or evidence against using dosage LD.
Complete calls only, deterministic fixture, no seed.

Run from repository root with CPython 3.12.11:

```sh
p=examples/inference_showcase/dosage_phase_ld
python -m pip install -r "$p/requirements.txt"
python -m unittest discover -s "$p" -v
python -m examples.inference_showcase.dosage_phase_ld.demo | diff -u "$p/expected.tsv" -
```

[scikit-allel API](https://scikit-allel.readthedocs.io/en/stable/stats/ld.html#allel.rogers_huff_r) · [Rogers and Huff (2009)](https://doi.org/10.1534/genetics.108.093153)
