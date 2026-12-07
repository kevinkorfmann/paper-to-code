# Same neutral allele frequency in the census, different offspring

Both synthetic parental populations have 90 females, 10 males, and 50 marked copies among 200 autosomal copies (25%). We change only how those copies are distributed across the two parental pools. All parents are equally likely to reproduce within their sex. Each of 100 offspring inherits one copy from each pool. The SLiM Wright–Fisher model has no selection, new mutation, migration, or recombination.

| Female / male frequency | Expected offspring frequency | SLiM mean frequency | Expected / simulated offspring heterozygosity |
| --- | ---: | ---: | ---: |
| 25% / 25% | 25% | 24.96% | 37.50% / 37.52% |
| 20% / 70% | 45% | 44.95% | 62.00% / 61.87% |

The census weights the female and male frequencies 90:10, but each offspring's two autosomal copies give the two gamete pools equal weight. For female and male frequencies p_f and p_m, the expected offspring frequency is (p_f + p_m)/2. Independent gamete draws give heterozygosity p_f(1−p_m) + p_m(1−p_f). This is a one-generation shift from a specified parental state, not ongoing directional change or evidence of selection.

SLiM 4.0.1, CPython 3.12.16 locally, 2,048 independent demes per scenario with fixed simulator seeds in the output. The tests also cross two oppositely fixed pools in either direction: every offspring must be heterozygous. With SLiM 4.0.1 on PATH, run from the repository root:

```sh
python -m unittest examples.slimulations.sex_stratified_parents.test_demo -v
python -m examples.slimulations.sex_stratified_parents.demo --check-sample
```

[SLiM 4 paper](https://doi.org/10.1086/723601) · [SLiM 4.0.1 source and manual](https://doi.org/10.5281/zenodo.7331688) · [Hardy–Weinberg and parental gamete frequencies](https://www.nature.com/scitable/knowledge/library/the-hardy-weinberg-principle-13235724/)
