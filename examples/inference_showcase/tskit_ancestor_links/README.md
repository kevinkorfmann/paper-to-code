# Nearest listed ancestors are not all ancestors

**Tool:** tskit `TreeSequence.link_ancestors`.
[Official API and edge semantics](https://tskit.dev/tskit/docs/stable/python-api.html#tskit.TableCollection.link_ancestors).

Two synthetic modern haploid samples (0 and 1), a younger ancestor A (node 2,
time 2), and an older ancestor B (node 3, time 4) span 100 bp. Both samples
descend from B everywhere. Along [0,60), they descend through A; along
[60,100), B is their immediate parent.

The returned links describe the most recent listed ancestor on each interval,
preserving links between listed ancestors where relevant. If B is the only
listed ancestor, direct links to modern samples cover 200 sample-bp. Listing A
as well reduces B's direct-to-sample links to 80 sample-bp and creates a 60-bp
B-to-A link. B's total inherited span is still 200 sample-bp (A transmits the
left 60 bp to each sample). Even adding the B-to-A edge once to the direct
sample span would yield only 140, not 200.

The full-tree calculation counts each modern sample's inherited bases on each
tree. This is a deterministic genealogy summary conditional on supplied trees
and node labels, not inferred ancestry from genotypes, an admixture estimate,
or a claim about the correctness of inferred trees.

Tested with Python 3.12.16, tskit 1.0.3, NumPy 2.5.5. No randomness, seed,
external dataset, credentials, or GPU required.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python example.py
```

See `expected.txt` for the exact output. Five deterministic tests cover edge
identities, spans, unchanged total inheritance, and ancestor-list order.
