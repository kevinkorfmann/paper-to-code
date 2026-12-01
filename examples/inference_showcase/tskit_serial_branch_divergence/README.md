# tskit: branch divergence is not twice TMRCA for serial samples

Branch divergence estimates the mean path length between samples on supplied,
dated genealogies. In a connected tree, a pair sampled at ages a and b with
MRCA age T has path length (T - a) + (T - b). Therefore, branch divergence
divided by two equals T only when both samples are at time zero.

This synthetic 100-bp tree sequence has no mutations. Both pairs have MRCA ages
100 and 300 generations over 25 and 75 bases, respectively. Moving one sample
from age 0 to age 80 reduces branch divergence from 200 to 120 in the first
window and from 600 to 520 in the second. The span-weighted mean changes
from 500 to 420, but (distance + sum of sample ages) / 2 stays 250 generations.

The estimand is conditional on the supplied genealogy, its time units, sample
times and analyzed span. The calculation does not date the trees, estimate
population split times, or infer divergence from variant data. Restrict a
real comparison to intervals where the pair has an inferred common ancestor;
do not interpret disconnected trees as having an observed coalescence time.

Deterministic fixture; no random seed. Verified using CPython 3.13.2,
tskit 1.0.2 and NumPy 2.4.3. To reproduce from this directory:

    python -m pip install tskit==1.0.2 numpy==2.4.3
    python -m unittest -v
    python demo.py | diff -u sample_output.json -

[tskit divergence API](https://tskit.dev/tskit/docs/stable/python-api.html#tskit.TreeSequence.divergence)
· [Site/branch statistics paper](https://doi.org/10.1534/genetics.120.303253).
