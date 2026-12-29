# Shared founder drift creates covariance without changing marginal drift

Two synthetic neutral haploid populations each undergo exactly two
Wright–Fisher count draws of N=20 gene copies, starting at p=1/2.
In the shared-founder arm they inherit the same random first-generation
frequency F and then drift independently conditional on F. In the
independent-founder arm each lineage gets its own first-generation draw.
All replicates, including allele loss/fixation, contribute.

For one lineage the marginal variance after two generations is

    V = p (1-p) [1 - (1 - 1/N)^2] = 0.024375.

Conditional on founder frequency, the two second-generation allele
frequencies are independent. The law of total covariance gives Cov(A,B)
= Var(F) = 0.0125 for the shared founder, and 0 for independent founders.
Since the expected frequencies coincide, E[(A-B)^2] = 2(V-Cov(A,B)).
Thus the expected squared difference is 0.02375 vs 0.04875 despite
identical marginal drift. This is the principle of shared drift informing
a covariance-based population history analysis, not a fit to real
population data or a reproduction of TreeMix.

Observed covariance was 0.012516 for the shared-founder arm and -0.000094
for the independent-founder arm; observed mean squared differences were
0.023862 and 0.048945. Both arms had means close to 0.5 and marginal
variances close to 0.024375.

The model uses SLiM/Eidos binomial allele-count transitions, not an
individual-level genotype or genome simulation. No mutation, selection,
migration, recombination, sampling/measurement error, or uncertainty
about the initial allele frequency. There are 50,000 independent pairs
per arm with seed 20261229. The Python analysis includes an independent
finite enumeration of transition moments, bounds and tests of all arms.

References:
- [Pickrell & Pritchard (2012), Inference of Population Splits and Mixtures
  from Genome-Wide Allele Frequency Data](https://doi.org/10.1371/journal.pgen.1002967).
- [Haller & Messer (2023), SLiM 4](https://doi.org/10.1086/723601).

Six unit tests and exact seeded output replay passed with SLiM 4.0.1 (official source commit 09fcf604a06307cf75098dfa0a2171a9b7852216, SHA256 verified) and Python 3.12.16. From this directory with
SLiM on PATH (or set SLIM_BIN to its executable):

```sh
python -m unittest -v demo
python demo.py | diff -u expected.json -
```
