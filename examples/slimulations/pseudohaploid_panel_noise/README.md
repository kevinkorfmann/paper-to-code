# One allele per diploid: the same frequency, different sampling noise

In this original one-locus SLiM toy, each fixed panel has 100 diploids and exactly 100 copies of A among 200 chromosomes. The panels differ only in how those copies are grouped. We make one fair pseudohaploid call per individual and repeat *only the observation* 100,000 times. No life cycle, sequencing error, allele bias, missingness, or across-locus linkage is modeled.

If there are H heterozygotes and a AA homozygotes, the called A count is a + Binomial(H, 1/2). Its expected frequency is the true diploid frequency. Conditional on this fixed panel, the variance of the called frequency is H/(4 × 100²), not necessarily the variance of 100 independent calls drawn from an unstructured population.

| AA / Aa / aa | Mean called frequency observed | Mean squared error around 0.5 observed | Exact variance |
|---|---:|---:|---:|
| 50 / 0 / 50 | 0.50000 | 0.000000 | 0.000000 |
| 25 / 50 / 25 | 0.49993 | 0.001252 | 0.001250 |
| 0 / 100 / 0 | 0.49996 | 0.002497 | 0.002500 |

The count of calls does not change, but which individuals could return either allele does. This example does not estimate variability from drawing a new panel of individuals.

Use SLiM 4.0.1 and Python 3.14.5 (standard library only). In this directory:

```sh
SLIM=slim python -m unittest -v
slim -s 20261218 model.slim | grep '^RESULT ' | diff -u expected.txt -
```

Rows contain H, true diploid A count, replicates, sum of called counts, and sum of squared deviations from 50 calls. The tests also check moments on seed 20261219. Pass an executable path in SLIM if needed.

Sources: [Mathieson et al. (2018), Methods: one randomly selected sequence per individual and SNP](https://doi.org/10.1038/nature25778); [Haller & Messer (2023), SLiM 4](https://doi.org/10.1086/723601). This is not a reproduction of the ancient DNA analysis.
