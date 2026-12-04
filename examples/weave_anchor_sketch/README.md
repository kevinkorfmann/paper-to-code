# Update checkpoint sketches from the recurrence

An original width-one illustration of [WEAVE §3.2, equations 3–4](https://arxiv.org/html/2611.36893v1#S3.SS2)
(Liu et al., Nov. 27, 2026 preprint). For a state update
`H' = d H + u vᵀ` and fixed anchor `A`, its residual obeys
`R' = d R + (d − 1) A + u vᵀ`. Precompute the two anchor projections
and project the rank-one write using vector dot products. The update
never builds a dense residual; the tests do so as an independent control.

The anchor correction matters: a half decay with no write and an initially
zero residual still produces nonzero sketches. The supplied three-step
example agrees exactly with dense projection, but two distinct residuals
can give the same number in every sketch entry. Exact projection does
not imply exact reconstruction.

This educational fixture does not implement rank recovery, quantization,
checkpoint integration, or benchmark quality, latency, or memory usage.
The vectors are fixed coordinate probes, not the paper's production sketch
configuration. Standard library only, no random seeds.

```sh
python -m unittest discover -v
python demo.py | diff -u sample_output.json -
```
