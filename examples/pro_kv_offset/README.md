# PRO-KV: why the key mean belongs before RoPE

An original two-channel, one-head diagnostic based on §4.1–4.3 of Mohamed et al., [*Your KV Cache Quantizer Forgot to Subtract the Mean: Pre-RoPE Offset Removal with PRO-KV*](https://arxiv.org/html/2612.19709v1#S4), arXiv:2612.19709v1 (preprint, 12 December 2026).

Let `k_t` be a key before the position-dependent rotation `R_t` and `c` the mean of the initial prompt keys. PRO-KV reconstructs each cached key as

```
R_t c + Q(R_t k_t - R_t c)
```

where `Q` includes quantization and dequantization. Without rounding this is exactly `R_t k_t`, for any mean. Averaging already-rotated keys can cancel the offset across positions. Simply dropping `R_t c` instead of restoring it changes attention scores differently at different positions.

The synthetic fixture uses four identical prompt keys `(12,0)` and four held-out keys with small deviations in the second coordinate. A quarter-turn at each position makes the post-rotation prompt mean exactly zero. With the same symmetric max-absolute 3-bit quantizer for all methods, the latter mean is ineffective. The pre-rotation mean is `(12,0)` and the centered residuals happen to be exactly representable. MSE is per scalar of the four held-out keys. Attention L1 is the sum of absolute changes in probabilities across all eight keys for one fixed already-rotated query, relative to full precision.

| Method | Held-out key MSE | Attention L1 |
| --- | ---: | ---: |
| Unmodified Q3 | 0.875 | 0.071409 |
| Post-RoPE mean + Q3 | 0.875 | 0.071409 |
| Pre-RoPE mean + Q3 + restoration | 0 | 0 |
| Pre-RoPE mean + Q3, no restoration | 72 | 0.789916 |

A separate shifted-key counterexample demonstrates that a stale prompt mean can worsen quantization: for key `(0,1)` and offset `(12,0)`, the raw toy quantizer gives MSE 0, but centering and restoring gives MSE 0.5. The offset need not remain constant across generation.

## Run

Python 3.12 or 3.14, standard library only. From this directory:

```sh
python -m unittest -v demo
python demo.py | diff -u expected.tsv -
```

Six unit tests cover prompt means, arbitrary-angle rotation and exact add-back, signed and zero quantization, the synthetic improvement, softmax invariance versus position-dependent shifts, and the stale-offset counterexample. No random seed is needed.

This is not a reproduction of PRO-KV's LLM or engine benchmarks. Rotations use an exact quarter-turn for the deterministic fixture rather than a model's rotary frequencies, and the toy quantizer has seven symmetric levels, one real scale per key and no bit packing or Hadamard/codebook machinery. The mean is kept in floating point; we do not model finite-storage overhead, latency, throughput, values, or real-model accuracy. Zero error is a property of the chosen synthetic residuals, not a general guarantee.
