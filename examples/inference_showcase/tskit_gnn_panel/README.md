# A reference-panel swap changes GNN

The input is a deterministic two-tree tskit sequence over ten position units. Four haploid samples are represented: a focal sample, two candidate representatives of A, and one of B. The focal sister is the near A sample over positions [0, 3), and B over [3, 10). The far A sample is outside the focal/A-near/B subtree on both spans. No seed, mutations or inferred demographic parameters are involved.

For each marginal tree, GNN finds the first ancestor of the focal with another reference descendant, counts the reference groups there, and averages the fractions by the span of each tree. Both panels have one A and one B sample; swapping just the A representative changes which ancestor qualifies on [0, 3). Sample sets are disjoint and the focal is initially outside both.

Run with Python 3.12.11, tskit 1.0.3 and NumPy 2.5.4:

```sh
python example.py
python -m unittest -v example.py
```

Output:

```text
A-near: A=0.300, B=0.700
A-far : A=0.000, B=1.000
```

GNN describes relative proximity on the supplied trees and panel, not admixture fractions, and it inherits errors in inferred genealogies. Equal panel sizes do not make the members interchangeable.

[tskit GNN documentation](https://tskit.dev/tskit/docs/stable/python-api.html#tskit.TreeSequence.genealogical_nearest_neighbours) · [Kelleher et al., 2019](https://doi.org/10.1038/s41588-019-0483-y)
