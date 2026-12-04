# A fixed reciprocal migrant swap couples local frequencies

Two demes each have 100 diploids, all initially homozygous at one neutral,
synthetic marker. The marked state starts at frequencies 0.20 and 0.80.
SLiM's nonWF model draws 20 adults without replacement independently from
each deme, then swaps those adults. This is a physical swap, not sampling
migrant parents; there is no reproduction, fitness, mutation, or mortality
between the before and after counts.

Both sample counts are hypergeometric. The expected frequencies after
the swap are 0.32 and 0.68, and the variance of either is
2 × 20 × 0.2 × 0.8 × (100−20) / ((100−1) × 100²) ≈ 0.000517172.
Across 2,048 replicates, the observed means were 0.320156 and 0.679844.
The observed variance in A was 0.000526991. Their correlation was −1:
equal census sizes and no gains or losses force their sum to stay 1.
The pooled count was exactly 200 marked copies in every replicate.

This shows how a closed movement event creates dependent local counts.
It does not predict a correlation of −1 after births, deaths, external
migration, or sampling error.

SLiM 4.0.1 and CPython 3.12.16; simulation seed 20261224.
Run with SLiM on PATH from this directory:

```sh
python -m unittest discover -v
python demo.py | diff -u sample_output.json -
```

[SLiM 4 paper and manual archive](https://doi.org/10.1086/723601)
