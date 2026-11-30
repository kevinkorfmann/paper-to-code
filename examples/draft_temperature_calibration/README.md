# Draft temperature changes acceptance, not the target distribution

[Liu et al., Draft Calibration for Speculative Decoding](https://arxiv.org/html/2611.33111v1#S5.SS1)
(November 24, 2026 preprint) adjust the draft temperature while keeping the
target distribution fixed. This original toy enumerates one verification
step for a three-token vocabulary. It does not train or run a language model.

For target p and draft q, accepting a proposal x with probability
min(1, p[x]/q[x]) retains mass min(p[x], q[x]) at x. The total acceptance
probability is one minus the total variation distance. On rejection,
draw from the normalized positive part of p−q. Adding the two paths
recovers p exactly in real arithmetic, even though acceptance changes.

With target (0.70, 0.20, 0.10) and draft (0.48, 0.32, 0.20), changing
draft temperature from 1 to 0.5 raises acceptance from 0.780 to 0.918.
Swapping target and draft distributions makes the same temperature
adjustment lower acceptance to 0.573. In both cases the emitted
distribution remains the fixed target. The top-ranked token doesn't
change. This is a single-step toy, not an estimate of accepted sequence
length, runtime, serving throughput, or a recommended default temperature.

From this directory, with CPython 3.14.5 and no third-party packages:

```sh
python3 -m unittest -v
python3 demo.py | diff -u sample_output.json -
```

The [sample output](sample_output.json) is deterministic. The tests
include equal and disjoint support, exact correction, and the reversal
of the temperature effect.
