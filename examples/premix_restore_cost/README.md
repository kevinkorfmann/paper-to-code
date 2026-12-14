# The deepest cached prefix is not always cheapest to restore

An original, deterministic example of the one-tier-cost calculation on a
single request path in [Premix, §4.2, Algorithm 1](https://arxiv.org/html/2612.17776v1#S4.SS2)
(arXiv preprint, December 10, 2026).

A restore at position p needs the KV blocks through p and a recurrent state
at p. Its cost is their total load cost plus replay of the suffix. Position
zero is always possible by replaying the full prompt. Missing any earlier
KV block makes deeper restore points unusable in this single-path model.

With four blocks and states at positions 2 and 4, restore at 2 costs 6
units of replay; restore at 4 costs 14 units of loading when the last two
blocks and the state are on host. Warming only the blocks ties at 6
(the toy keeps the shallower point on ties). Warming both the blocks and the
state makes restore at 4 free in the toy. Removing the second KV block
forces full replay at cost 12 even if the deepest state is cached.

The arithmetic isolates the paper's planning rule. Costs are synthetic
integers, not measured latencies. It omits branching, scheduling,
eviction, actual caches and model inference. No dependencies or random
draws. From the repository root with CPython 3.14.5:

```sh
python -m unittest examples.premix_restore_cost.test_demo -v
python -m examples.premix_restore_cost.demo | diff -u examples/premix_restore_cost/output.txt -
```
