# Same pair, different reference: tskit site relatedness

A deterministic ten-tip tree has one A→G mutation. Derived-allele frequencies
are 3/4 in A (four chromosomes), 1/2 in B (four), and 0 in C (two).
Only A–B is scored, with the same tree and genotypes in both runs.

With `mode="site", polarised=True, proportion=False, span_normalise=False`,
the single derived allele contributes `(p_A − mean(p)) (p_B − mean(p))`.
Here the mean weights **sets**, not chromosomes. Using A and B as the
reference gives mean 5/8 and relatedness −1/64. Including C gives mean 5/12
and relatedness +1/36. The pooled chromosome frequency with C is 1/2,
which would instead give zero. Turn centering off and the raw derived-allele
sharing term remains 3/8 with either reference.

See [expected.tsv](expected.tsv) for checked output. This is a relative
single-site allele-sharing score with complete haploid calls, not a pedigree
kinship coefficient or a genome-wide calibration. Use a consistent reference
when comparing centred results. No random draws or external data.

Verified with CPython 3.12.16, tskit 1.0.3, and NumPy 2.5.5. From this directory:

```sh
python -m pip install -r requirements.txt
python demo.py --test
python demo.py | diff -u expected.tsv -
```

[tskit API](https://tskit.dev/tskit/docs/stable/python-api.html#tskit.TreeSequence.genetic_relatedness)
