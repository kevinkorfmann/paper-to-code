# Recurrent-state rounding: no drift can also mean no progress

An original scalar diagnostic inspired by Minseok Shin, [*Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs*](https://arxiv.org/html/2611.38968v1#S4.SS3), arXiv:2611.38968v1 (28 November 2026), especially Eq. 11 and §7.1.

Use a scalar recurrence `s_t = a*s_(t-1) + u_t` and a fixed grid of spacing `h=1`. For ordinary round-to-nearest storage, each update reads the previously rounded state. For feedback, following Eq. 11, add the *previous* residual after the recurrence and before rounding:

```
p = a * stored + u + residual
stored = Q(p)
residual = p - stored
```

Read `stored`, not `stored+residual`. This simplified scalar transition is not the full gated delta rule. The grid is unbounded, with exact rational arithmetic and round-to-nearest, ties-to-even. No random seed, bit packing or dynamic quantizer scales are needed.

With `a=1`, starting at zero and adding `1/10` ten times, plain rounding remains at zero: each write proposes `0.1`, which rounds back to zero. A cache entry written once and read repeatedly does not have this repeated overwrite failure. Feedback accumulates the lost fractions, so the stored value reaches `1`, exactly matching the full-precision state at the tenth step. At intermediate steps the stored output can still be wrong. For this additive case, `stored+residual` equals the exact state by induction, so the stored error is at most half a grid step. Re-quantizing an already on-grid value is idempotent, but a small *change* can still disappear.

A caveat: this invariant is special to `a=1`; the feedback rule in Eq. 11 adds an undamped residual after the transition. With `a=1/2` and three increments of `1/4`, exact state is `7/16`, plain rounding is `0`, feedback is `1`, and feedback has the *larger* absolute error at that checkpoint. This is a counterexample to universal pointwise improvement, not a critique of the paper's empirical aggregate results. Feedback also needs an extra residual buffer, which in the paper is held at full precision. The toy does not implement other features of the quantizer, train a model, reproduce real-model accuracy, or measure latency or storage savings.

## Run

Python 3.12+; standard library only. From this directory:

```sh
python -m unittest -v demo
python demo.py | diff -u expected.tsv -
```

Seven tests cover idempotence, signed tie handling, small updates, the additive invariant, no-write storage, the decay counterexample and invalid parameters. `expected.tsv` is the hand-derived exact rational trace.
