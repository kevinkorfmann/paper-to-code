# Independent binomials do not describe drift at a three-allele locus

The SLiM model initializes 1,600 isolated Wright–Fisher populations of 20 diploids with one neutral locus. Each has 18 A, 18 B and 4 C chromosome copies. A and B are represented by mutually exclusive mutation types at the single position, and C by absence of both. With no mutation, fitness differences, migration or recombination, the model samples one offspring generation.

Each count marginally follows a binomial, but the vector follows a multinomial. In frequency units, Cov(A,B) = −0.45²/40 = −0.0050625; observed −0.0048337 using seed 59123. Independent Binomial(40, 0.45) counts assign 15.59% probability to A+B>40, an impossible outcome. This probability is exact from summing the binomial masses, not an estimate from the SLiM replicates.

The result is one generation at fixed starting frequencies in a finite idealized population; it says nothing about selective effects or correlations between different loci. Tested with SLiM 4.0.1 and Python 3.12.11, standard library only.

```sh
cd examples/slim_multiallele_drift
SLIM=slim python -m unittest -v
python demo.py --slim slim | diff - sample_output.json
```

The sample records the SLiM version/build string, so a build date difference can change that line without changing the statistics.
[Multiallelic Wright–Fisher transition](https://academic.oup.com/sysbio/article/66/1/e30/2670014) · [SLiM documentation](https://messerlab.org/slim/)
