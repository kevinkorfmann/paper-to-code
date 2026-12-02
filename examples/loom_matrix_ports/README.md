# Loom ports: swap two routes without changing what the writers store

An original, dependency-free toy inspired by [Xiao et al., Loom Attention, Nov 23, 2026 preprint, §§2–3.1](https://arxiv.org/html/2611.30634v1#S3.SS1). It isolates the same-token, cross-depth matrix ports and a restricted fixed-wiring control.

Each writer adds the outer product of its slot key and its content vector into that token's matrix. Each reader multiplies its slot query into the resulting matrix. This is equivalent to mixing the original content with query–key dot products as coefficients. In our two-token fixture the writer keys and values are the same in both tokens. One-hot read queries select the two distinct contents in one order at the first token and in reverse order at the next. If both writes use the same single slot, both unit queries read the same sum instead.

The control enumerates all 16 fixed binary supports for two writers and two readers and all binary gate choices at each token. Neither diagonal can be selected from a fully connected support without keeping cross-edges: both writers and both readers must be on. A support with just the diagonal handles one token but not the other. The claim is about row/column gating with one writer and reader per role and fixed nonzero edges, not about all Transformers, multiple heads per role, nonlinear layers, or cancellations.

The ports are hand-set. This omits learned gates, normalization, horizontal token attention and the rest of the model. Separate tokens get separate matrices even when their writes are identical. These exact integer checks do not measure quality, speed or model memory.

Run with CPython 3.14.5 and no dependencies from this directory:

```sh
python3 -m unittest discover -v
python3 demo.py
```
