# The SNP trees stay the same, but branch diversity changes

A deterministic tskit fixture: two contemporaneous haploids, three ten-base
intervals with root ages 1, 9 and 3 generations, and two single-hit biallelic
sites at positions 5 and 25. There is no site in the old middle tree. All calls
are complete; no model is fitted and no RNG is used.

Site diversity counts pairwise differences per unit sequence length. Here it
stays at 2/30. Branch diversity is mean pairwise tree distance, weighted by
physical span; with two present-day samples the tree distance is twice the
root age. Full-tree branch diversity is (10×2 + 10×18 + 10×6)/30.
With `reduce_to_site_topology=True`, the site-free tree vanishes and this
version places the new breakpoint at 25, so the same statistic is
(25×2 + 5×6)/30. The ages at the two SNPs stay fixed. Default simplification
keeps the three intervals in this fixture.

Use [site-topology reduction](https://tskit.dev/tskit/docs/stable/python-api.html#tskit.TreeSequence.simplify) only if the information it discards is irrelevant to the downstream analysis. This fixture shows a change in a [branch statistic](https://tskit.dev/tskit/docs/stable/stats.html), not a general direction of bias or an estimate from empirical haplotypes.

Reference: CPython 3.12.11, tskit 1.0.3, NumPy 2.5.4. Install tskit and NumPy
at those versions in a fresh environment. From the repository root run:

```sh
python -m unittest examples.inference_showcase.tskit_site_topology_reduction.test_demo -v
python -m examples.inference_showcase.tskit_site_topology_reduction.demo | diff -u examples/inference_showcase/tskit_site_topology_reduction/sample.txt -
```
