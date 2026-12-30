# Selection changes score variance without changing marginal allele frequencies

An original two-locus SLiM/Eidos count experiment illustrating the
linkage-disequilibrium component of the Bulmer effect. Four haplotypes
`00,01,10,11` start at equal frequency. The haploid additive score is A+B,
so before selection both alleles have frequency 1/2 and score variance 1/2.
The selected haplotype pool is specified exactly:

- neutral: keep all four haplotypes;
- stabilizing: retain only `01,10` (score 1);
- disruptive: retain only `00,11` (scores 0 and 2).

Both alleles retain expected frequency 1/2 in all three pools. In the next
meiosis, draw the two parental haplotypes independently from the pool and
inherit the second marker from the other homolog with probability r. Compare
r=0 and r=1/2. This gives q_{00},q_{01},q_{10},q_{11}=(1/8,3/8,3/8,1/8)
for the freely recombining stabilizing arm and the opposite pattern for the
disruptive arm. No additional selection is applied to gametes.

For marker indicators A and B, score variance is
`pA*(1-pA) + pB*(1-pB) + 2D`, with `D = f11 - pA*pB`.
The first two terms are the genic variance of this haploid score. It remains
0.5 in expectation in every arm. Selection changes the covariance term,
and free recombination halves it. Observed plug-in variances and LD use
100,000 gametes per arm rather than the infinite-population values.

| Selected pool | r | Expected score variance | Observed score variance |
|---|---:|---:|---:|
| neutral | 0 | 0.5 | 0.501469 |
| neutral | 0.5 | 0.5 | 0.500039 |
| stabilizing | 0 | 0 | 0 |
| stabilizing | 0.5 | 0.25 | 0.251045 |
| disruptive | 0 | 1 | 1.000000 (rounded) |
| disruptive | 0.5 | 0.75 | 0.749640 |

The key contrast is that the **same marginal frequencies and genic variance**
do not determine score variance. With both loci unlinked, one meiosis still
retains half of the selection-generated LD in expectation. This toy is a
haploid score and conditional pool, not the infinitesimal Bulmer model,
not a diploid breeding-value estimate, and not a whole-genome simulation or
long-term equilibrium. There is no mutation, migration, drift between
successive generations, or environmental trait variance. Monte Carlo
variation arises from independent gamete draws; plug-in estimates have
finite-sample bias, whereas the analytic expectations concern the pool.

## Reproduction

Tested locally with SLiM 4.0.1 and Python 3.14.5, standard library only.
Seed 20261230. Put `slim` on PATH and run from this directory:

```sh
python3 -m unittest -v demo
python3 demo.py | diff -u expected.json -
```

Six tests passed and exact output replayed, including complete probability
enumeration, variance decomposition, independent multinomial count checks,
and same-seed replay. All data are synthetic.

- [Bulmer (1971), The Effect of Selection on Genetic Variability](https://doi.org/10.1086/282718)
- [Bulmer (1974), Linkage disequilibrium and genetic variability](https://doi.org/10.1017/S0016672300014920)
- [Haller & Messer (2023), SLiM 4](https://doi.org/10.1086/723601)
