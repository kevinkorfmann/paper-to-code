# The same window medians can hide different whole-sequence medians

Two synthetic, fully connected tree sequences each contain two contemporaneous
haploids and two 100-base windows. The pair's most recent common ancestor is
either 10 or 100 generations old. Each window's median is the first age at
which the span-weighted cumulative count reaches half the window. There are
no variants, fitted trees, missing bases, or random draws.

| Fixture | Bases at age 10 by window | Window medians | Pooled median |
| --- | --- | --- | --- |
| More young ancestry | 90, 40 | 10, 100 | 10 |
| Less young ancestry | 60, 10 | 10, 100 | 100 |

In both cases the mean of the window medians is 55, which is not the pooled
median. Recompute the quantile over the full interval or aggregate span-weighted
counts on common age bins first (binning can limit resolution). This summarizes
coalescence on supplied dated trees, not a population split time.

Reproduce with Python 3.12.16, tskit 1.0.3 and NumPy 2.5.5:
`python -m pip install tskit==1.0.3 numpy==2.5.5`,
`python -m unittest -v`, `python demo.py`.
Five local tests and output replay passed.

[tskit pair coalescence quantiles](https://tskit.dev/tskit/docs/stable/python-api.html#tskit.TreeSequence.pair_coalescence_quantiles)
