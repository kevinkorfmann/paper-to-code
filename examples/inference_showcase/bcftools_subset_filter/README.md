# Filtering on allele frequency before vs after sample subsetting

This deterministic example uses four diploid samples (A1, A2, B1, B2) at four
biallelic synthetic SNPs, with complete GT calls and correct INFO/AC and AN
throughout. The estimand for each filter is the **sample alternate-allele
frequency**, AC/AN; it is not the population frequency or the minor allele
frequency. The threshold 0.4 is chosen solely to expose the ordering effect.

Run with bcftools on PATH:
```sh
python3 demo.py
python3 -m unittest -v demo
python3 demo.py | diff -u expected.tsv -
```

The example was verified with bcftools 1.23.1 / htslib 1.24 and Python 3.14.5.
There are no random draws or seeds.

| Position | Full AC/AN | A-only AC/AN |
|---|---:|---:|
| 10 | 4/8 | 0/4 |
| 20 | 2/8 | 2/4 |
| 30 | 4/8 | 2/4 |
| 40 | 1/8 | 0/4 |

The commands that produce the three comparisons are:
```sh
bcftools view -s A1,A2 -i 'INFO/AC / INFO/AN >= 0.4' toy.vcf
bcftools view -i 'INFO/AC / INFO/AN >= 0.4' -Ou toy.vcf \
  | bcftools view -s A1,A2
bcftools view -s A1,A2 -Ou toy.vcf \
  | bcftools view -i 'INFO/AC / INFO/AN >= 0.4'
```

The first two retain sites 10 and 30. The third retains 20 and 30.
The one-command output updates AC/AN for the retained samples, so site 10
is printed with zero alternate copies despite satisfying the original filter.
Site 20 passes the A-only cutoff but not the full panel cutoff.

These are two different ascertainment rules. Neither is inherently preferable:
use explicit ordering to match the intended population and scientific question.
This demonstration is for the explicit INFO expression in this version,
not all filtering flags, arbitrary INFO annotations, missing calls or
multiallelic variants. The Python check independently recounts GT alleles on
every returned row.

The [bcftools view documentation](https://samtools.github.io/bcftools/bcftools.html#view)
describes the ordering and recommends separate commands when ordering matters.
