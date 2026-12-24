# Equal mean brood sizes, unequal expected allele frequencies

This original one-generation count-only example uses the SLiM 4.0.1 Eidos
interpreter. There are n haploid clonal parents of each genotype at the
start (A frequency 1/2). Each A parent produces exactly 2 offspring.
Each B parent independently produces either 0 or 4 offspring with
probability 1/2. Both genotypes therefore have expected brood size 2.
The number of offspring differs between replicates; every offspring is
counted, with no density regulation, new mutation, migration, sex or
shared environmental variation. We do not instantiate genomes or track
individual trajectories.

For K ~ Binomial(n, 1/2), the offspring fraction of A is
2n/(2n+4K) = n/(n+2K). Across equally weighted replicate populations,
the exact expectation is the sum over k=0,...,n of
C(n,k) * 2^(-n) * n/(n+2k). This function is strictly convex in K:
E[A fraction] exceeds A's initial 1/2 for variable B broods even
though the mean brood sizes match. Pooling offspring across replicates
instead would weight by census size and obscure this distinction.
As n increases, the variation in average B brood size shrinks and
the single-generation expected advantage decreases.

| Parents per type | Exact mean A frequency | Simulated mean |
| --- | --- | --- |
| 2 | 0.58333333 | 0.58332417 |
| 10 | 0.51348619 | 0.51353760 |
| 100 | 0.50125943 | 0.50124382 |

Each arm uses 200,000 independent draws. The equal-brood control gives
exactly 1/2 for each size. MC_SE is the standard error across replicate
fractions, not uncertainty in the theoretical expectation. This toy
illustrates selection on reproductive variance within a generation;
it does not estimate long-term fixation probabilities, nor does it test
Gillespie's full density-regulated diffusion model.

## Reproduce

Tested locally with SLiM 4.0.1 and CPython 3.14.5.

```sh
slim -s 20261224 model.slim
python3 check.py
```

The six tests compare seeded replay, output schema, mean brood size,
exact binomial expectations, size dependence and the deterministic
equal-brood control. The expected TSV records the seeded output after
the SLiM startup messages. Exact replay is a version-specific fixture.

## Background

- Gillespie, J.H. (1974). Natural selection for within-generation
  variance in offspring number. Genetics 76:601–606.
  https://doi.org/10.1093/genetics/76.3.601
- Haller, B.C. & Messer, P.W. (2023). SLiM 4: Multispecies
  eco-evolutionary modeling. https://doi.org/10.1086/723601
