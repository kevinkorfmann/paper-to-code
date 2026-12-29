# Isolated samples: site diversity versus called pairs

This deterministic tskit example demonstrates a missing-data convention for
site-mode diversity. The input is a synthetic tree sequence, not a real
population panel. Haploids A and B share a root over 100 bases; C is an
isolated sample across the same sequence. At position 50, a mutation changes
A from ancestral A to G.

`TreeSequence.variants()` reports alternate, ancestral, missing (1, 0, -1)
at the site by default. Setting `isolated_as_missing=False` reports (1, 0, 0).
In tskit 1.0.3, `diversity(span_normalise=False)` uses the latter
ancestral-state convention for isolated samples without a mutation. Its
two differing pairs out of three yield 2/3. Explicitly restricting to pairs
with observed calls gives 1/1, or 1.0. A mutation directly on C makes it
called despite isolation: (1, 0, 1), with both all-pair and called-pair
diversities 2/3.

The estimand is mean pairwise allele difference at this one site, without
normalizing by sequence length. Default normalization divides the sum by
the 100-base span. The called-pair computation counts distinct unordered
pairs, treating -1 as missing and returning NaN if fewer than two calls
exist. This is not a recommendation to treat all missing calls as
ancestral. Nor does one-site pairwise deletion estimate population-level
diversity without assumptions about the missingness process and callable
sequence denominator. For a real dataset, decide what constitutes a
callable base and how missingness and changing pair counts are handled
before pooling sites. A tree sample marked isolated is not necessarily
missing at every site.

## Reproduce

Tested in Python 3.12.16 with tskit 1.0.3 and NumPy 2.6.0.
No random draws, so no seed is needed.

```sh
python -m pip install -r requirements.txt
python example.py
python -m unittest -v
python example.py | diff - expected.txt
```

All six unit tests passed and output replayed byte-for-byte in the
recorded environment. The version header may differ on another Python
runtime.

- [tskit statistics and missing-data convention](https://tskit.dev/tskit/docs/stable/stats.html)
- [Variant API](https://tskit.dev/tskit/docs/stable/python-api.html#tskit.TreeSequence.variants)
- [Diversity API](https://tskit.dev/tskit/docs/stable/python-api.html#tskit.TreeSequence.diversity)
