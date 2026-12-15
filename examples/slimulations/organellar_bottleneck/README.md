# A neutral bottleneck preserves the mean but can erase a marker

A bottleneck samples 10 or 100 copies with replacement from a synthetic
pool in which 10 of 100 labels carry a neutral marker. SLiM clonal
individuals stand in for single copies (only genome1 is counted; both
homologues have the same marker state). Each of the 2,048 draws per
treatment starts from the same donor pool. No selection, new mutation,
subsequent expansion, or organelle turnover is modeled.

For p=0.1, the sampled allele fraction has mean p, variance p(1-p)/n,
and probability (1-p)^n of containing no marker. Mean sample fractions
in the two treatments were 0.096875 and 0.100381, but loss occurred in
721/2,048 versus 0/2,048 draws. Zero observations at n=100 are compatible
with its small but nonzero model probability (0.9^100).

SLiM 4.0.1, CPython 3.12.11, seed 627121. With SLiM on PATH or SLIM_BIN:

```sh
python demo.py | diff -u output.csv -
python -m unittest -v
```

[SLiM 4](https://doi.org/10.1086/723601) ·
[Empirical context: mitochondrial mutation, drift and selection](https://doi.org/10.1038/s41588-026-02858-7)
