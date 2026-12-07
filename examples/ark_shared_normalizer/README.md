# Two routed memories, one denominator

A scalar, causal toy for Bick et al., [Not Every Token Deserves Softmax](https://arxiv.org/abs/2612.06276v1), December 3, 2026 preprint, [§3.1, equations 4–6](https://arxiv.org/html/2612.06276v1#S3.SS1).

Each key is routed once: retain it for the exponential kernel, or fold it into a linear summary. Both memories receive the same step decay. The query mixes their value numerators and their masses *before* division. The two linear state scalars are the decayed feature sum and feature-times-value sum, not a separately normalized output.

At step 2 the retained value 10 has mass 0.25 and the compressed value 0 has mass 1.0. One denominator gives 2.0. Normalizing the branches independently and then averaging would give 5.0, despite using the same two branches. The tests compare the streaming readout against explicit causal sums at every prefix across all 16 routing masks.

From this directory, with CPython 3.12+ and no dependencies:

    python -m unittest discover -v
    python demo.py | diff -u sample_output.json -

This is an original teaching implementation with fixed routes and scalar inputs, not a trained router, model reproduction, numerical stability study, or speed benchmark. It uses direct exponentiation for small finite logits and keeps a simple retained list rather than an optimized cache.
