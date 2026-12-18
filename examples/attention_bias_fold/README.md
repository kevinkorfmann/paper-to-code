# When a folded attention bias stops acting like a bias

An original, two-dimensional, one-head toy for §3.2 of [Utkarsh Kanwat, *Folding Attention Biases into Keys Makes Compacted KV Caches Run on Standard Kernels*](https://arxiv.org/html/2610.36520v1#S3.SS2) (arXiv preprint v1, October 27, 2026).

The explicit logit is q·k/√2 + β. Moving each key by √2 β u gives the usual dot-product logit with an implicit bias of β(q·u). Fit u on two context queries using the paper's ridge covariance direction normalized to mean projection one. The toy uses two identical zero keys, values 0 and 1, and biases 0 and log(3). Three held-out queries show what changes when the projection is 1, 0, or 2:

```text
q·u  explicit  folded  dropped
1.0  0.750     0.750   0.500
0.0  0.750     0.500   0.500
2.0  0.750     0.900   0.500
```

The second key's attention probability is also the scalar output. At projection one the bias is exact, even for a query not in the calibration set. At zero it vanishes; at two the odds become 9:1 instead of 3:1. With nonidentical initial keys the fold identity still holds at projection one.

From this directory with Python 3.12 (standard library only):

```sh
python -m unittest -v
python demo.py | diff -u expected.txt -
```

This isolates the folding identity and a tiny direction fit, not cache selection, value refitting, a model benchmark, or kernel timing. It assumes finite toy-scale inputs and non-degenerate calibration data.
