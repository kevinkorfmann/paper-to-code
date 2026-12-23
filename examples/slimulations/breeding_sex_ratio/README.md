# Same census, different odds of shared ancestry

A tiny SLiM/Eidos model of Mendelian autosomal inheritance. Two random gene
copies from **distinct offspring** can come from exactly the same parental
copy even when the adult census is unchanged.

Each of the two offspring independently draws one maternal and one paternal
copy uniformly from the diploid breeding pools. We sample one of these two
homologs per offspring uniformly at random. All parental copies have distinct
ancestry IDs, so a collision means a pair coalesces in the immediately previous
generation. Random mating, equal expected success within the sexes, no
selection, no mutation and no linked sites.

For Nf females and Nm males, the probability of both copies being maternal
is 1/4, and matching a specific maternal copy given that event has probability
1/(2 Nf). Likewise for males:

    P(collision) = 1/(8 Nf) + 1/(8 Nm) = 1/(2 Ne)
    Ne = 4 Nf Nm / (Nf + Nm)

At census 100, a 50:50 breeding ratio gives Ne=100 and probability 0.005.
A 95:5 ratio gives Ne=19 and probability about 0.026316, over five times
higher. Reversing the sexes leaves the exact probability unchanged.

## Reproduce

Tested with SLiM 4.0.1 and Python 3 (standard library only).

```sh
slim -v
slim -s 20261223 sex_ratio.slim
python3 -m unittest -v test_sex_ratio.py
```

Set `SLIM_BIN` to an executable path if it isn't on PATH. The tests check
census, agreement with the exact binomial expectation, the increase with
skew, sex symmetry, and byte-identical replay against `expected.tsv`.
The exact RNG replay is for SLiM 4.0.1; other versions may draw differently.

## Observed result, one million independent pairs per arm

| Females:males | Shared copies | Probability | Exact probability |
| --- | ---: | ---: | ---: |
| 50:50 | 5,026 | 0.005026 | 0.005000 |
| 95:5 | 26,310 | 0.026310 | 0.026316 |
| 5:95 | 26,410 | 0.026410 | 0.026316 |

This is a count-only toy executed inside SLiM, not a forward simulation of an
entire genome or an estimate of effective size from empirical pedigrees.
It samples independent pairs of offspring (not every pair in one shared
realization). It omits overlapping generations, changing sex ratio,
nonrandom mating, reproductive skew within sexes, and deeper genealogies.

## Source

Wright, S. (1931), *Evolution in Mendelian Populations*, Genetics 16:97–159,
especially pp. 109–111 (breeding sex ratios).
https://doi.org/10.1093/genetics/16.2.97
