# The same mean ancestry can conceal different variation among offspring

A two-marker, one-generation synthetic SLiM 4.0.1 Wright–Fisher example.
Every one of 20,000 diploid parents carries a source-A marker on the same
homologue at both loci, **A1 A2 / a1 a2**. The markers are neutral, are separated
by one abstract base gap, and stand in for ancestry-informative markers.
There is random mating, no mutation, migration, or fitness difference. In
each arm the probability of recombination in the marker gap is r. We measure
the fraction of the four marker copies in each diploid offspring originating
from the A homologue. It is not a continuous whole-genome ancestry fraction.

## Exact expectation

If G is the number of source-A markers in a gamete, the probabilities of
G=0, 1, 2 are ((1-r)/2, r, (1-r)/2). An offspring receives two independent
gametes conditional on the identical founder genotypes; its score X is
(G1+G2)/4. E[X]=1/2, Var(X)=(1-r)/8, and the total probability of X=0 or
X=1 is (1-r)^2/2. At r=0.5 the two markers assort independently, but are still
modeled as adjacent abstract positions with an unlinked recombination fraction.

| r | Simulated mean | Exact variance | Simulated variance | Extreme score fraction |
|---:|---:|---:|---:|---:|
| 0.00 | 0.497725 | 0.125000 | 0.126582 | 0.506350 |
| 0.25 | 0.503038 | 0.093750 | 0.093244 | 0.278950 |
| 0.50 | 0.498837 | 0.062500 | 0.062527 | 0.126200 |

The mean stays near one half even as variance roughly halves. Completely
linked markers are inherited together, so all-A or all-a marker scores are
more common. The result is a controlled illustration of assortment variance,
not an inference of admixture time or a realistic whole-genome distribution.
The three arms start independently with fixed seeds; the estimates are
within-cohort population moments rather than replicate-level standard errors.

## Reproduce

Tested with SLiM 4.0.1 and CPython 3.14.5. From the repository root:

```sh
python3 -m unittest examples.slimulations.ancestry_marker_variance.test_demo -v
python3 -m examples.slimulations.ancestry_marker_variance.demo --check-sample
```

[Gravel (2012), Population Genetics Models of Local Ancestry](https://doi.org/10.1534/genetics.112.139808)
discusses ancestry variance due to assortment in a much richer migration model;
this example is an independent two-marker derivation.
