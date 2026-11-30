# Same mutation rate, different allele models

In a neutral synthetic haploid population of 32 copies, start all copies
at one allele. Each generation samples 32 parent copies independently with
replacement. Each offspring copy then mutates with probability 0.035.
A mutation either flips between two states or produces an entirely new
allele. After 25 generations, compare allele richness and gene diversity,
the probability two copies drawn *with replacement* have different states.

With SLiM 4.0.1 and CPython 3.14.5:

```sh
python3 check.py
```

The checker runs 2,048 seeded replicates per model. It tests the exact
zero- and full-mutation controls, allele-count bounds, and agreement
with the finite-population gene-diversity expectation within five
Monte Carlo standard errors. See [sample output](sample_output.txt).
SLiM runs an explicit Eidos haploid Wright–Fisher loop; the model does
not use SLiM's usual diploid reproduction or built-in mutation machinery.

If J is the current probability of a same-state draw, then two distinct
offspring slots agree after mutation with probability (1-u)^2 J under
infinite alleles, or 1/2 + (1-2u)^2 (J-1/2) under binary flipping.
With replacement the two draws hit the same offspring slot with
probability 1/32, which gives the exact recurrence in the checker.

This is a single-locus, neutral, transient demonstration, not an
equilibrium estimate or a model of nucleotide substitution. The
mutation probability is high to make the contrast visible in a short run.

Reference: [Kimura & Crow (1964), The Number of Alleles That Can Be
Maintained in a Finite Population](https://doi.org/10.1093/genetics/49.4.725).
