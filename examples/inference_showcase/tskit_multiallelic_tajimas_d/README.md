# When a single site adds two to tskit's segregating count

This deterministic example uses six haploid samples and one supplied tree. There
is one physical polymorphic position in each of the first two 10-unit windows.
The allele counts are (4,2) and (2,2,2). The last window has no mutations.

| Window | Polymorphic positions | tskit S | Mean pairwise differences | Tajima's D |
|---|---:|---:|---:|---:|
| [0,10) | 1 | 1 | 8/15 | +0.850568 |
| [10,20) | 1 | 2 | 12/15 | -0.410669 |
| [20,30) | 0 | 0 | 0 | undefined |

In site mode, tskit sums the number of observed alleles minus one per position.
Tajima's D uses that convention for S, not a count of physical polymorphisms.
Pairwise differences are raw totals here, not divided by window span. In the
second window the numerator is 0.8 - 2/H5; substituting the physical count would
give 0.8 - 1/H5 and the opposite sign. That substitution is not a correction:
the classical infinite-sites null does not allow triallelic sites. This fixture
illustrates a software convention, not a test for selection or demography.
Keep the site handling explicit when comparing outputs of different tools.

Run with CPython 3.12.11, tskit 1.0.3 and NumPy 2.5.4. No seed is required.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python demo.py | diff -u expected.tsv -
```

[tskit API](https://tskit.dev/tskit/docs/stable/python-api.html#tskit.TreeSequence.Tajimas_D)
· [Tajima (1989)](https://pmc.ncbi.nlm.nih.gov/articles/PMC1203831/)
