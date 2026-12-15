# The same MRCA does not guarantee one genealogical IBD segment

This deterministic example runs with CPython 3.12.11 and tskit 1.0.3:

```sh
python demo.py | diff -u output.txt -
python -m unittest -v
```

The two haploid samples share a common ancestor of age two on both sides
of position 10 in a 20-unit sequence. At first, the ancestral paths on both
sides have the same nodes but are represented by distinct adjacent edge
rows. The second fixture switches to a different intermediate parent at
position 10, without changing the MRCA or its age.

tskit counts genealogical IBD along a shared ancestor and continuous edge
paths. It reports two segments of span 10 before edge squashing in both
fixtures. Squashing joins adjacent identical edges in the first fixture,
producing one segment of span 20. It changes neither the first fixture's
genealogy nor the second fixture's distinct parents. With min_span=15,
only the squashed identical-edge fixture produces a segment.

The input has known ancestry and no mutations; this is not inference
from SNPs. Squashing here is safe because the synthetic duplicate edges
carry no metadata. It is not a general remedy for missing ancestors,
simplified ARGs, or genuine changes of path.

[tskit IBD documentation](https://tskit.dev/tskit/docs/stable/ibd.html) ·
[A forest is more than its trees](https://doi.org/10.1093/genetics/iyaf198)
