# tskit: changing the weight on time can reverse which tree is closest

The Kendall–Colijn distance compares rooted trees on the same labeled samples.
It measures discrepancy between two supplied trees, not the accuracy of their
underlying inference or a posterior probability. The pairwise coordinates count
edges or sum lengths from the root to each pair's most recent common ancestor.
The metric also includes pendant-edge coordinates. Lambda interpolates between
the topology and branch-length vectors before taking the Euclidean norm.

This deterministic fixture uses four contemporaneous samples, three valid
single-tree sequences, no genotypes, and no simulated mutations. The reference
has split AB|CD, cherry ages 1 and root age 2. One candidate keeps the split
but moves the root to 20. The other keeps the ages but has split AC|BD.
With lambda=0 the distances are 0 and 2. At lambda=0.1 they are 2.545584
and 2. The older tree differs by 18 generations on each of two cherry
coordinates; the incompatible split differs by one unit on four coordinates
for both vector components. Pendant edges all stay the same.

Absolute time units affect mixed distances, so compare trees on a consistent
time scale and report lambda. A different weight need not improve empirical
reconstruction. The example does not infer trees or estimate dates.

Verified with CPython 3.13.2 and tskit 1.0.2. From this directory, with
tskit installed in the active Python environment:

```sh
python -m pip install tskit==1.0.2
python -m unittest -v
python demo.py | diff -u sample_output.json -
```

[Sample output](sample_output.json) · [tskit API](https://tskit.dev/tskit/docs/stable/python-api.html#tskit.Tree.kc_distance) ·
[Kendall & Colijn (2016)](https://academic.oup.com/mbe/article/33/10/2735/2925548).
