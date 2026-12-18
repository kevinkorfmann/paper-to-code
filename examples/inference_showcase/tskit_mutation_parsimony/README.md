# Same tip alleles, different parsimonious mutation histories

Given a supplied local tree and observed tip alleles, [tskit Tree.map_mutations](https://tskit.dev/tskit/docs/stable/python-api.html#tskit.Tree.map_mutations) maps a minimum-change explanation. It does not infer the tree, estimate mutation times, or tell which equally parsimonious history happened.

The synthetic quartet is ((0,1),(2,3)), with internal nodes 4 and 5 and root 6. Node times only establish valid parent-child ordering; the objective counts changes, not elapsed time.

| Tips (0,1,2,3) | Supplied ancestral allele | Returned changes |
|---|---|---|
| G G A A | A | G on node 4 |
| G G A A | G | A on node 5 |
| G A G A | A | G on tips 0 and 2 |
| G ? G ? | A | G on root 6 |

Nodes identify the child of the edge carrying a change; a change on the root can occur above the sampled tree. Missing values are not observations of A or G. The last render fills the missing tip states as G, but these are implied by one minimum-change explanation, not measured calls or confident imputations. An exhaustive binary-state test verifies the minimum under the stated ancestral allele, including a potential change above the root.

Run in this directory using Python 3.12.11 and tskit 1.0.3 (NumPy 2.5.4 in the tested environment):

```sh
python -m pip install tskit==1.0.3 numpy==2.5.4
python -m unittest -v
python demo.py | diff -u expected.json -
```

Original deterministic example; no RNG, inferred dates, or empirical validation.
