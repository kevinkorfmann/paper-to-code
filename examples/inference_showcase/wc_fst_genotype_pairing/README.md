# Same allele counts, different Weir–Cockerham FST

One synthetic biallelic autosomal SNP, two disjoint groups of eight diploid individuals, complete calls. Population A always has [12 ref, 4 alt] copies; B always has [4 ref, 12 alt]. We pair the same copies into diploid genotypes in two different ways.

| Heterozygotes per population | Weir–Cockerham θ | Hudson FST |
| --- | ---: | ---: |
| 4 | 0.371428571 | 0.36 |
| 0 | 0.314285714 | 0.36 |

The Weir–Cockerham method uses observed heterozygosity in estimating its within- and among-population variance components, then reports sum(a) / sum(a+b+c). Hudson here uses allele counts and called chromosome counts only, so it cannot distinguish these two panels. The genotypes are stipulated, not simulated (no RNG). This tests what these estimators use, not which estimates real differentiation better. A single hand-picked locus supplies neither a genome-wide estimate nor an uncertainty interval.

Run from repository root with CPython 3.12.11, scikit-allel 1.3.13 and NumPy 2.3.5. The existing lockfile can provision an isolated environment:

```sh
python -m pip install --require-hashes -r examples/inference_showcase/scikit_allel_fst/requirements.lock
python -m unittest examples.inference_showcase.wc_fst_genotype_pairing.test_demo -v
python -m examples.inference_showcase.wc_fst_genotype_pairing.demo --check-sample
```

[scikit-allel docs](https://scikit-allel.readthedocs.io/en/latest/stats/fst.html) · [Weir & Cockerham (1984)](https://doi.org/10.1111/j.1558-5646.1984.tb05657.x) · [Bhatia et al. (2013)](https://pmc.ncbi.nlm.nih.gov/articles/PMC3759727/)
