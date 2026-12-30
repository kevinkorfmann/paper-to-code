# Online kernel ridge: forget a pair, not just its inverse row

An original small numerical illustration motivated by Hammal, Zweigenbaum
and Corro, *Just-in-Time Speculative Decoding*, arXiv:2612.35758v1,
21 December 2026 (preprint), [§§3.2 and 4.2](https://arxiv.org/html/2612.35758v1#S4.SS2).
Their drafter learns a regression from verified target-model features online
and updates the kernel-ridge solution as pairs are added and forgotten.

This demo implements the one-pair specialization with scalar inputs and
scalar targets, not a language model. Let A be the regularized Gram matrix
on retained examples and P = inverse(A). If a new example has cross-kernel
vector k and regularized self-kernel d, the scalar Schur complement is
s = d - k^T P k. The expanded inverse is built using P, Pk and 1/s.
If example r is later removed, the correct retained inverse is the
retained block of P minus the outer product of column r, restricted to
retained indices, divided by P[r,r]. Simply slicing that block is not
valid except when the cross block is zero. For clarity the code computes
regression coefficients by multiplying the updated inverse by targets;
the paper updates the coefficients with a low-rank correction too.

In the linear-kernel control (ridge=1), use pairs (1,1), (2,3) and
query x=1. Append (3,4), then forget (1,1). Predictions are 7/6 at first,
19/15 after appending, and 9/7 after correctly forgetting. A naive sliced
inverse predicts 12/5 after deletion. Fresh batch regression on the two
retained pairs yields 9/7. Exact rational arithmetic checks these edge
cases. A second fixture uses a linear-plus-Gaussian kernel (amplitude
0.8, bandwidth 0.7, ridge 0.3) and compares the same update with a fresh
pivoted dense solve. Both agree to numerical tolerance; duplicate inputs
are included in a test to check regularization.

This example does not model token embeddings, drafting trees, supervised
feature prediction in a real model, multi-row updates, practical solver
stability, acceptance rates, or throughput. A numerical inverse update
can accumulate rounding error over many steps; the exact equality of the
mathematical formula does not imply numerical stability. The fixtures
contain no random draws, upstream code, paper figures or actual model
weights. All experiment numbers are hand-set and computed locally.

## Reproduction

Python 3.14.5 locally; standard library only. From this directory:

```sh
python -m unittest -v demo
python demo.py
python demo.py | diff -u expected.tsv -
```

Six tests and byte-for-byte output replay passed locally. The tests compare
each update to independent batch fitting, verify a rational inverse identity,
check the wrong slicing control and test removal/restart and positive ridge.

Source: [Hammal et al., arXiv:2612.35758v1](https://arxiv.org/abs/2612.35758v1),
[§4.2 and Appendix A](https://arxiv.org/html/2612.35758v1#S4.SS2).
