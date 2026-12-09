# Entropy-triggered KV refresh: why a dense read is not a cache repair

An original scalar two-layer toy inspired by [Guan et al., *Sparse Attention
with Entropy-Triggered KV Refresh*](https://arxiv.org/abs/2611.38285v1)
(arXiv v1, 2026-11-27, §§4.1 and 5.5).

The inputs are three fixed scalar tokens, `[4, -1, 0]`. Layer 1's
full attention uses a uniform causal mean. Sparse attention reads only the
newest token. Layer 1's outputs become layer 2's cached values. Layer 2's
dense read weights positions 1, 2, 3, …, equivalent to attention logits
`log(i)` for one-based position i. Its sparse read uses the latest value.
The readout produces two logits, `(score, -score)`. At a sparse step the
toy checks the Shannon entropy in nats. If it exceeds 0.5 and at least two
positions have elapsed since the last repair, it replays the unrefreshed
suffix with dense attention, replaces the stale values, and takes the
dense readout. Dense replay is causal and does not change the token inputs.

At the third step:

| Condition | Attention score |
|---|---:|
| Sparse cache and sparse read | 0 |
| Sparse cache and dense read | 1/3 |
| Repaired cache and sparse read | 1 |
| Repaired cache and dense read | 5/3 |

A dense read of stale values does not reconstruct the dense model state.
This illustrates the two ablations in §5.5, not a replication. It has
fixed keys, one scalar per cache position, hand-set thresholds and fixed
tokens. No training, GPU kernels, timing, generated text, or claim that
entropy reliably detects errors in real models. No randomness or data files.

From the repo root, use CPython 3.14.5 (see `.python-version`). No dependencies.

```sh
python -m unittest examples.entropy_kv_refresh.test_demo -v
python -m examples.entropy_kv_refresh.demo | diff -u examples/entropy_kv_refresh/expected.json -
```
