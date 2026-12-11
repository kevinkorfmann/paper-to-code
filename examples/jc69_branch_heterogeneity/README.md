# Same mean branch distance, different site diversity

Two synthetic tskit tree sequences have two haploid samples and two equal blocks of 50,000 sites. Both have a span-weighted mean pairwise branch length of 2 generations. The first has coalescence times (1, 1), the second (0.25, 1.75). Overlay independent finite-site JC69 mutations using msprime and measure tskit site diversity.

At a site with pairwise branch distance d and symmetric JC69 rate u, expected observed divergence is 3/4 (1 − exp(−4ud/3)). This saturates at 3/4 and is concave in d, so averaging it across different distances is not the same as evaluating it at their mean. The high rate u=0.5 is deliberately artificial. The linear infinite-sites scaled branch statistic u*d is the same for both sequences; it is not a valid probability at arbitrary rates.

Seeded results: observed 0.54919 versus 0.44599; analytic expectations 0.55230 versus 0.44494. This is a tool demonstration, not a genome-specific rate or coalescence estimator. Two tips, known trees, equal spans, no missingness and a single fixed model are assumed. Exact outputs depend on the package versions.

Tested with Python 3.12.11, msprime 1.4.4, tskit 1.0.3 and NumPy 2.5.4:

```sh
cd examples/jc69_branch_heterogeneity
python -m pip install msprime==1.4.4 tskit==1.0.3 numpy==2.5.4
python -m unittest -v
python demo.py | diff - sample_output.json
```

[tskit statistics](https://tskit.dev/tskit/docs/stable/stats.html) · [msprime mutation models](https://tskit.dev/msprime/docs/stable/mutations.html)
