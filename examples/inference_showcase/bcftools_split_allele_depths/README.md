# A multiallelic split changes the denominator of an allele read fraction

Use the original deterministic two-sample VCF to track `AD[1] / sum(AD)` for a focal ALT allele after `bcftools norm -m -any`. This is a read-support estimate conditional on the depths represented in the row, not a population allele frequency or a genotype call.

At the triallelic site, sample SYN1 has GT 1/2 and depths A=12, C=8, G=7 (total 27). The default split retains only the original reference and focal ALT depths: C is 8/20 = 40%, and G is 7/19 ≈ 37%. With `--keep-sum AD`, the omitted ALT depth is added to the first bin, giving C 8/27 ≈ 30% and G 7/27 ≈ 26%. The first bin then describes **non-focal** support, not exclusively reference reads. Neither focal ALT numerator changed, yet both rows cross a toy 35% cutoff. That cutoff is illustrative, not a filtering recommendation for this or any genotype.

Using `--multi-overlaps .` changes the split GT from 1/0 and 0/1 to 1/. and ./1 for SYN1 without changing its AD in this fixture. An already biallelic control is unchanged under all three modes. The fixture sets DP equal to original summed AD. Real DP can differ from summed allele-assigned depth, so inspect tag definitions and decide whether the desired denominator is reference plus focal ALT, all allele-assigned reads, or something else before comparing samples.

Tested on bcftools 1.23.1 / htslib 1.24 with CPython 3.14.5. No random seed. From this directory:

```sh
python3 -m unittest discover -v
python3 demo.py
```

[Official bcftools norm documentation](https://samtools.github.io/bcftools/bcftools#norm)
