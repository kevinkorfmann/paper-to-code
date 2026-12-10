# Same mean coalescence time, different waiting-time distributions

Use msprime’s deterministic DemographyDebugger to compute the mean, the median
(interpolated from survival), and the probability of coalescing by generation
2,000 for two present-day haploid lineages. The input is a specified structured
coalescent, not sequence data: two demes with 1,000 diploid individuals each,
constant symmetric backwards migration, and no older split or size change.
There is no demographic fit, Monte Carlo uncertainty, or random seed.

For a same-deme pair, 100 times weaker migration changes the median from about
2,666 to 1,411 generations, while both means are about 4,000 generations.
A different-deme pair generally takes much longer under weak migration; its
mean is 54,000 rather than 4,500 generations.

In the same-deme state S, lineages coalesce at c = 1/(2N) and leave S for the
different-deme state D at rate 2m. The rate from D back to S is also 2m, so
E[T_D] = E[T_S] + 1/(2m). The first-step equation for S is
(c+2m) E[T_S] = 1 + 2m E[T_D]. Thus E[T_S] = 4N whenever m > 0.
Lower migration reduces escape from the original deme, but escaped pairs can
contribute a very long waiting-time tail. At exactly zero migration same-deme
pairs instead have mean 2N; different-deme pairs never coalesce in this model.
The exact cancellation is a property of this symmetric, constant model and
sampling design, not a general estimator of effective size or a claim about
real populations.

Tested with Python 3.12.11, msprime 1.4.4 and NumPy 2.5.4. The run uses a fixed
time grid and numerical integration; results are saved rounded to the shown
precision.

```sh
python -m pip install msprime==1.4.4 numpy==2.5.4
python demo.py
python -m unittest -v
```

[DemographyDebugger API](https://tskit.dev/msprime/docs/stable/api.html#msprime.DemographyDebugger)
and [Baumdicker et al. 2022](https://doi.org/10.1093/genetics/iyab229).
