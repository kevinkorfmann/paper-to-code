# Overlapping sets can include self-pairs in cross-group divergence

The deterministic tree sequence contains three haploids A, B and C with
a single biallelic site and calls 0,1,1. The repeated derived state on
two branches is a synthetic fixture. In site mode with no span
normalization, the estimand is the mean number of differences per
pair over the whole interval.

* Cross-set {A,B} versus {B,C}: the four ordered cross pairs have
  differences 1,1,0,0. B–B contributes a zero, yielding 0.5.
* Explicitly excluding B–B gives 2/3, a different estimand.
* Passing {A,B} twice as separate sets yields 0.5 because the cross
  comparison includes both self-pairs. Within one set, index (0,0)
  counts distinct samples and yields 1.0.

Use disjoint groups when you want ordinary cross-population comparisons.
If samples overlap by design, specify whether self-pairs belong in the
estimand. The fixture has complete haploid calls, no sampling inference,
and no random seed.

Run from this directory. Verified with CPython 3.12.11, tskit 1.0.3 and
NumPy 2.5.4.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -v
python demo.py | diff -u sample_output.json -
```

[tskit divergence API](https://tskit.dev/tskit/docs/stable/python-api.html#tskit.TreeSequence.divergence)
