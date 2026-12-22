# The same surviving backcross ratio can arise at different stages

This is a count-based, one-generation synthetic SLiM/Eidos model of an
Aa x aa backcross. It does not model genes, molecular drivers or a specific
organism. Each arm has 2,048 replicate crosses of 1,000 initial zygotes.

- Transmission arm: the heterozygous parent passes A with probability 0.75;
  both progeny classes survive.
- Viability arm: Mendelian transmission (0.5); survival of Aa is 1 and survival
  of aa is 1/3.
- Matched Mendelian control: use the same fair transmission draws but omit
  mortality.

Under the count model, the large-census fraction Aa before selection is
0.75 versus 0.5; afterward it is 0.75 versus
0.5 / (0.5 + 0.5/3) = 0.75.
The expected viability-arm surviving fraction is 2/3.
These are proportions of the **Aa genotype**, not diploid allele frequencies
(the A frequency is half the Aa fraction in this backcross). The output pools
replicate counts. Observations must be taken before the affected survival stage
to discriminate the two stylized scenarios. Adult data alone do not generally
identify when distortion happened. No multigeneration trajectory, mutation,
recombination, or fitness inference is modeled.

Context: [A Pooled Sequencing Approach Identifies a Candidate Meiotic Driver
in Drosophila (2017)](https://pmc.ncbi.nlm.nih.gov/articles/PMC5419488/)
discusses how differential viability can mimic non-Mendelian segregation.
The parameters here are invented for illustration, not fitted to that study.

Tested in SLiM 4.0.1, seed 20261222. Run:

    slim -s 20261222 model.slim

Five embedded checks and exact replay of the summary in output.txt passed with
that version. No external data or packages needed.
