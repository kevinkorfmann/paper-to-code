# Crossover interference: same adjacent rates, different outer-marker recombination

A single-generation, three-marker SLiM toy. Start identical neutral diploids in coupling phase `ABC/abc`. Draw gametic ancestry switches in the two adjacent gaps, then check the inferred switch pattern using the offspring’s marker states. There are 20,000 diploids and 40,000 transmitted gametes per treatment, with independently recorded seeds. No selection, new mutation, migration, gene conversion, or chromosome-specific calibration.

Both treatments have adjacent recombination fractions 0.20 and 0.20 in expectation. With independent switches, the four probabilities (none, left, right, both) are (0.64, 0.16, 0.16, 0.04). With double switches excluded but the same marginals, they are (0.60, 0.20, 0.20, 0). Outer-marker phase switches if exactly one gap switches, so the exact outer fractions are 0.32 and 0.40. In general the outer fraction equals the sum of the adjacent rates minus twice the double-switch probability.

The recorded runs gave outer fractions **0.321825** and **0.400225**. For every joint switch pattern, counts from SLiM’s imposed breakpoints exactly matched counts independently computed from transmitted marker alleles. “Switches” refer to a transmitted chromatid’s ancestry, not tetrad-wide crossover counts. The no-double setting is an idealized complete-interference comparison, not a mechanistic or organism-specific model. The simulator disables its default breakpoint generator and imposes the specified categorical distribution; it does not infer an interference parameter.

From the repo root, using CPython 3.14.5 and SLiM 4.0.1 on PATH (both pinned in CI):

    python -m examples.slimulations.crossover_interference.demo
    python -m unittest examples.slimulations.crossover_interference.test_demo -v
    python -m examples.slimulations.crossover_interference.demo --check-sample

The sample stores exact seeded counts. Tests verify the analytic marginals, simulation counts against multinomial-cell binomial deviations, exact marker/callback agreement, and rejection of malformed output. Python uses only its standard library.

Background: [Sturtevant’s three-point linkage work (1913)](https://doi.org/10.1002/jez.1400140104); [SLiM 4.0.1 manual](https://gensoft.pasteur.fr/docs/SLiM/4.0.1/SLiM_Manual.pdf), recombination callback. Original synthetic source and fixtures, under the repository’s MIT license.
