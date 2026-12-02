# A dominant advantage moves fastest at low frequency, a recessive one at high frequency

In this original one-locus SLiM toy, the founder census is set to exact Hardy–Weinberg counts at allele frequency p = 0.1 or 0.9. Only one Wright–Fisher generation is simulated. Parental fitnesses for aa, Aa and AA are 1, 1 + hs and 1 + s. Set s = 0.2 and compare recessive (h = 0), additive (h = 0.5) and dominant (h = 1), with a separate neutral control at each p. Populations contain 400 diploids; there is no migration or new mutation.

With q = 1 − p, expected offspring frequency is [p²(1 + s) + pq(1 + hs)] divided by mean parental fitness. Subtracting p gives s p q [h + (1 − 2h)p] divided by mean fitness. A rare advantageous recessive allele is mostly in heterozygotes, where it has no advantage. When the advantageous dominant allele is already common, most remaining copies of the alternative are in heterozygotes, where their disadvantage is masked. The recessive and dominant cases therefore trade places in the ordering of the one-generation response.

Mean changes in percentage points, 1,024 replicates per cell:

| Founder frequency | Recessive | Additive | Dominant | Neutral |
| --- | ---: | ---: | ---: | ---: |
| 10% | +0.16 | +0.92 | +1.56 | −0.01 |
| 90% | +1.43 | +0.74 | +0.17 | +0.02 |

These are mean changes after a single reproduction step at fixed founder counts, not fixation probabilities or empirical estimates. The test compares all simulated means and standard errors with the binomial predictions for independent draws from the fitness-weighted gamete pool.

Tested with SLiM 4.0.1 and Python 3.14.5. From this directory:

```sh
python3 -m unittest discover -v
python3 demo.py
```

[Haldane (1924), selection with dominance](https://doi.org/10.1007/BF02459574) · [Haller & Messer, SLiM 4](https://doi.org/10.1086/723601)
