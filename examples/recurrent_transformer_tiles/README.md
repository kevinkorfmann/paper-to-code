# One key tile can feed several future queries

A small scalar example inspired by Oncescu et al., [The Recurrent Transformer:
Greater Effective Depth and Efficient Decoding](https://arxiv.org/html/2604.21215v1)
(April 23, 2026 preprint), §2.2 and Appendix C, Algorithm 1.

At each position x, form a temporary self key/value from x. Read it alongside
past persistent pairs, compute output y = x + attention, and store the pair
based on y for later positions. A cache-from-input control instead stores x.
This demo uses scalar identity key/value projections, a scaled scalar query
and no normalization, MLP or learned parameters. Inputs and products are
intended to stay finite.

The direct recurrent implementation rereads every past key for every query.
The dyadic schedule instead takes p as the largest power of two dividing the
number t of finished tokens. It shares the p most recent keys with up to p
future queries, using stable online softmax. The tests enumerate every causal
pair on lengths 1–64 to show that they are each visited exactly once. For
eight tokens there are 28 strict-causal pairs in either traversal, while the
abstract count of persistent key loads drops from 28 to 12. Counts exclude the
temporary self pairs and do not model the cost of maintaining accumulators.

With uniform logits and input [1,0,0,0,0,0,0,0], the recurrent final readout is
1.0 and the input-cached final readout is 0.125. This is a hand-set example of
the recurrent path, not a trained model. The implementation keeps all keys
and does not benchmark a GPU kernel, numerical gradients, or model quality.

From the repository root, with CPython 3.14.5 (standard library only):

```sh
python -m unittest examples.recurrent_transformer_tiles.test_demo -v
python -m examples.recurrent_transformer_tiles.demo
python -m examples.recurrent_transformer_tiles.demo | diff -u examples/recurrent_transformer_tiles/expected.json -
```

The fixture is deterministic; no model weights, datasets, or random seeds.
