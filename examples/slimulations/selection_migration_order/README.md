# A migration pulse can leave a different signal before and after viability

One neutral resident type a and an immigrant type A with local viability 0.5;
all residents initially carry a. A pulse independently replaces each member
of a 10,000-member haploid census with A at probability 0.2. Type a
survives with probability 1. This is a one-census model with no mating,
new mutation or recombination. Population size is not restored after viability.
The simulation draws counts in Eidos inside SLiM, not explicit genomes.

If the pulse follows viability, the expected A fraction is m = 0.2.
If the pulse precedes viability, the large-census fraction is
m*w/(1-m+m*w) = 1/9. This ratio of expected counts is not asserted
to be the exact finite-census expectation. Compare the fractions after
both modeled events; the two snapshots are at different positions relative
to the pulse. With neutral viability the same pulse draws give identical
censuses in both orders.

Run `slim -s 20261221 model.slim` with SLiM 4.0.1. The 4,096 matched
replicates gave 0.111150 and 0.200128, respectively; the neutral control
was 0.200128 in both orders. Four in-model checks and exact output replay
passed. This is not a migration–selection equilibrium.

[Karlin (1976), Population subdivision and selection–migration interaction](https://sites.santafe.edu/~altenber/LIBRARY/REPRINTS/Karlin_population-subdivision.1976.pdf)
