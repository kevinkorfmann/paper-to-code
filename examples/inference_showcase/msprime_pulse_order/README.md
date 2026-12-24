# msprime: same-time pulses are ordered

A present-day lineage in population A is traced backwards through two mass migration events at generation 10. In one model the A→B half-pulse happens first, then B→C; in the other, the order is reversed. No ongoing migration, three constant-size demes. Population names are abstract. The input is a completely specified demographic model, not genotypes. The estimand is the probability that a single lineage sampled in A at time zero is resident in each deme at the queried time. The step at exactly generation 10 is before the pulses; 10.1 is after.

After A→B then B→C, 0.5 remains in A, 0.5×0.5 reaches B and 0.5×0.5 reaches C. In reverse order the lineage is still in A when B→C occurs, so the final probabilities are 0.5, 0.5, 0. Stable event sorting preserves ties. This is a deterministic debugger calculation, not a random simulation or an inferred admixture proportion. It does not estimate local ancestry tract length, joint probabilities for multiple lineages, or a historical migration schedule. In msprime the direction of lineage movement is backwards in time. Where appropriate, prefer explicit admixture and split events.

Tested msprime 1.4.5, NumPy 2.5.5. No random seed is needed.

```sh
python demo.py
python -m unittest -v demo
python demo.py | diff -u expected.tsv -
```

[msprime demographic models](https://tskit.dev/msprime/docs/stable/demography.html#pulse-mass-migration) · [lineage probabilities](https://tskit.dev/msprime/docs/stable/api.html#msprime.DemographyDebugger.lineage_probabilities)
