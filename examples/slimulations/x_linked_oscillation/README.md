# An X-linked marker can oscillate without selection

In both arms, every female copy at one marker starts marked and every male
copy starts unmarked. There is random mating, no selection, no recombination
and no new mutation. SLiM simulates 256 independent Wright–Fisher populations
of 80 individuals per arm for five reproduction steps, keeping 40 females and
40 males. The X arm models a non-pseudoautosomal locus under XX/XY inheritance.

If the female and male X frequencies are f and m, daughters receive one X from
each parent, so their expected X frequency is (f + m)/2. Sons receive their X
only from mothers, so their expected frequency is f. The expected difference
(f − m) changes sign and halves each generation. With equal numbers of both
sexes, the pooled frequency (2f + m)/3 stays at 2/3 in expectation. Drift
remains possible. In the autosomal control each sex receives one copy from
each parent and has an expected frequency of 1/2 from generation 1 onward.

See [expected.json](expected.json) for exact integer counts and derived
frequencies. This is a deliberately extreme starting split, not evidence for
ongoing sex-biased selection or nonrandom mating. Pooling is across equal-sized
replicates at each time point. Seeds: 20261209 (X), 20261210 (autosome).

Requires SLiM 4.0.1 on PATH, CPython 3.12+ and no Python dependencies.
From the repository root:

```sh
python -m unittest examples.slimulations.x_linked_oscillation.test_demo -v
python -m examples.slimulations.x_linked_oscillation.demo --check-sample
```

[Backenroth & Carmi, 2019, X-chromosome equilibrium after sex-biased admixture](https://pmc.ncbi.nlm.nih.gov/articles/PMC6781167/) · [SLiM 4](https://doi.org/10.1086/723601)
