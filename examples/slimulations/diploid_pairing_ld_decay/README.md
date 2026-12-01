# The same founder LD can decay at two different rates in the first meiosis

A synthetic SLiM 4.0.1 Wright–Fisher population starts with 100 AB and 100 ab
autosomal haplotypes, so the signed gametic LD D = f(AB) − f(A)f(B) is 0.25.
Either put one of each haplotype into every diploid, or choose 100 of the
200 chromosome slots uniformly to receive AB. The haplotype counts are
identical. Only their pairing into diploids differs.

With recombination fraction r, an AB/ab parent transmits AB with probability
(1−r)/2, whereas homozygotes always transmit their own haplotype. With fraction
q of AB/ab parents, first-meiosis gamete-pool D is 0.25 − qr/2 because each
marginal frequency is 0.5. Under random pairing with the founder counts fixed,
the expected q is 100/199, so the expected gamete-pool D is 0.187186 at r=0.25.
With every diploid heterozygous it is 0.125. The observed mean newborn D is
0.187776 and 0.125060, respectively, and the no-recombination control gives
0.248814. The gamete-pool formulas precede finite offspring sampling, so they
are not exact predictions of the sampled product of marginal frequencies.
After the first random-mating generation, the r=0.25 curves both retain about
three quarters of the preceding mean D per generation.

Each treatment is a single isolated population type simulated 256 times
at N=100, with incidental selfing possible and no selection, migration,
gene conversion or mutation after initialization. The large r is for
illustration; this is not an admixture-date estimator or a natural-data fit.

Verified locally with SLiM 4.0.1 and CPython 3.14.5. Seed 20261201 per
treatment. From this directory with slim on PATH:

    python3 -m unittest -v
    python3 demo.py | diff -u sample_output.json -

[Loh et al. (2013), admixture LD](https://pmc.ncbi.nlm.nih.gov/articles/PMC3606100/)
· [Haller & Messer (2023), SLiM 4](https://doi.org/10.1086/723601).
