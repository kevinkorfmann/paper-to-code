# Same pair coalescence, different triple coalescence

A one-generation haploid Cannings example, implemented as explicit parent assignments in SLiM/Eidos. Each arm fixes 100 parents and 100 offspring, with no mutation, recombination or selection. Family sizes may be assigned to parent labels by an arbitrary random permutation without changing the statistic. The simulation samples ordered triples of distinct offspring without replacement; the first two also form a uniform pair. Each trial redraws from the same fixed-size family vector.

| Family sizes (parent counts) | Exact same parent for a pair | Exact same parent for a triple |
| --- | ---: | ---: |
| 50 × 2, 50 × 0 | 1/99 | 0 |
| 1 × 10, 5 × 2, 80 × 1, 14 × 0 | 1/99 | 120/161700 |

For k offspring, the exact probability is the sum of choose(family size, k) over parents, divided by choose(100, k). Both arms have exactly 50 same-parent pairs, but only the skewed arm has a family large enough for a triple. Matching a pair-based coalescence rate alone does not match all features of this one-generation genealogy; this is not a claim about large-population limits.

Run with SLiM 4.0.1 and Python 3.14.5:

```sh
slim -s 20261217 model.slim
python -m unittest -v test_model.py
```

Set SLIM to the executable path if it is not on PATH. The output columns are arm (0/1), offspring census, trials, pair events, triple events. For seed 20261217:

```text
RESULT 0 100 200000 2007 0
RESULT 1 100 200000 2016 147
```

[Population-genetic background](https://pmc.ncbi.nlm.nih.gov/articles/PMC7052052/) · [SLiM manual](https://www.benhaller.com/slim/SLiM_Manual.pdf)
