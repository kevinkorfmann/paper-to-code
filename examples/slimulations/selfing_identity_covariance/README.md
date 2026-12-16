# Unlinked loci can share a heterozygosity signal

In this one-generation, synthetic SLiM/Eidos model, half the offspring are
expected to be selfed. Founding diploid genotypes are independent across loci,
with allele frequency 0.5 and Hardy–Weinberg proportions. For each offspring,
the script samples two Mendelian gametes from one parent if selfed, or one
from each of two independent parents if outcrossed. No selection, mutation
or gametic LD is modeled. This is direct sampling in Eidos, not a multigeneration
SLiM population with explicit pedigrees.

A selfed offspring is heterozygous at a locus with probability 0.25:
half the parents are heterozygotes, and their selfed progeny are half
heterozygous. An outcrossed offspring has probability 0.5. Both loci then
have marginal heterozygosity 0.375, but the joint probability is
(0.25² + 0.5²)/2 = 0.15625, greater than 0.375² = 0.140625.
The covariance is 0.015625. Shuffling locus 2 among offspring keeps its
marginal count and removes the shared mating class in expectation.

The columns after the label are H1, H2, joint heterozygosity and covariance.
This illustrates identity disequilibrium, not association of alleles within
haplotypes and not a selfing-rate estimate. Other sources of variation in
inbreeding or correlated genotype errors can matter in real data.

Reference run: 100,000 offspring, SLiM 4.0.1, CPython 3.14.5, seed 17629.
From this directory run:

```sh
slim -s 17629 model.slim | grep '^RESULT '
python -m unittest test_model -v
```

Set `SLIM` to the binary path if it is not on PATH.
[SLiM 4](https://doi.org/10.1086/723601) ·
[David et al. (2007), multilocus heterozygosity and selfing](https://doi.org/10.1111/j.1365-294X.2007.03330.x).
