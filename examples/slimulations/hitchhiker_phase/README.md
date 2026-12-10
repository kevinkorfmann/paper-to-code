# The same neutral allele can hitchhike in either direction

This synthetic two-marker experiment starts all diploids as double heterozygotes,
either AB/ab (coupling) or Ab/aB (repulsion). A is a neutral marker. B affects
survival but not gamete production. Each random-mating arm produces 40,000
zygotes in SLiM, with exactly one possible breakpoint between the markers, drawn
with probability r. Offspring with zero, one or two B copies survive independently
with probabilities 1/(1+s)^2, 1/(1+s) and 1. The Eidos late callback samples this
viability filter and reports the surviving subset; it does not breed them.

In zygotes, both markers have expected frequency 1/2. Write D for the gametic
frequency of AB minus 1/4. Then D is +(1-2r)/4 in coupling and -(1-2r)/4 in
repulsion. Random union of gametes plus multiplicative viability lets each
gamete's weight factor as 1+s if it carries B, otherwise 1. Thus:

- Expected A among survivors: 1/2 + sD/(1+s/2).
- Expected B among survivors: (1+s)/(2+s), regardless of phase.
- Expected survival fraction: ((2+s)/(2(1+s)))^2.

At r=0.1, s=1, the expected survivor A frequencies are 63.33% and 36.67%.
The seeded run gives 63.82% and 36.75%, respectively. With effective independent
assortment (r=0.5), the survivor frequency is 49.83%. With s=0, all offspring
survive and the marker frequency is unchanged from zygotes exactly.

This is a one-generation viability demonstration, not a sweep, a fixation
probability, or a model of a particular organism. The four seeds start at
20261210. Exact replay was checked on Linux with SLiM 4.0.1 and Python 3.12.16;
the analytical tolerance checks separately test proximity to the expectations.

```sh
slim -v
python demo.py
python -m unittest -v
```

Set `SLIM=/path/to/slim` for tests if SLiM isn't on PATH, or pass
`--slim /path/to/slim` to the demo.

Background: [Maynard Smith & Haigh (1974)](https://doi.org/10.1017/S0016672300014634);
[Haller & Messer (2023), SLiM 4](https://doi.org/10.1086/723601).
