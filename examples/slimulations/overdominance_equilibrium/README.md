# Heterozygote advantage can pull an allele toward 40%, not 50%

One biallelic autosomal locus, 100 diploids per replicate, and relative parental
fitnesses AA = 0.7, Aa = 1, aa = 0.8. Each treatment starts with exactly the
Hardy–Weinberg genotype counts for its allele-A frequency. The SLiM
Wright–Fisher model produces one generation using fitness-weighted parent
sampling and Mendelian transmission, with no new mutation or migration.

Writing p for A frequency, its marginal fitness is 0.7p + (1−p); that of a
is p + 0.8(1−p). Equating them gives p = 0.4. The deterministic one-generation
offspring expectation is [0.7p² + p(1−p)] / mean fitness.

| Initial p | Expected change (percentage points) | Simulated mean change (percentage points) |
| --- | ---: | ---: |
| 0.10 | +1.617 | +1.734 |
| 0.40 | 0.000 | −0.027 |
| 0.70 | −3.772 | −3.903 |

There are 1,024 replicates per start and all are included. The middle row
has Monte Carlo standard error 0.111 percentage points. Deterministic
equilibrium means zero expected change under these starting conditions,
not absence of drift, indefinite polymorphism in a finite population, or
an inferred equilibrium in nature.

SLiM 4.0.1 and CPython 3.12.16; simulator seeds are in the output.
From this directory, with SLiM on PATH:

```sh
python -m unittest discover -v
python demo.py | diff -u sample_output.json -
```

For another SLiM location use SLIM_BIN for tests or --slim for the demo.
[Wright 1931, genetic equilibria](https://pmc.ncbi.nlm.nih.gov/articles/PMC1201091/)
· [SLiM 4](https://doi.org/10.1086/723601)
