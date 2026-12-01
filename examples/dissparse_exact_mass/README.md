# Top-p attention: hold the covered mass fixed, not the token count

This original, dependency-free example isolates the token-level selection
idea behind [DisSparse (Nazaraliyev, Sadredini & Abu-Ghazaleh,
arXiv v1, 21 November 2026)](https://arxiv.org/abs/2611.28522v1).
It computes all logits' softmax weights, chooses the smallest ranked prefix
meeting a probability-mass threshold, and renormalizes on that prefix.
Equal logits are ordered by token index. Negative infinity masks a token.

On eight synthetic tokens, top-3 retains 96% of a peaky row's mass but only
37.5% of a uniform row's mass. Top-p at 0.9 retains one token for the peaky
row and eight for the uniform row. The two budgets are not matched. In the
uniform fixture the top-3 scalar output has absolute error 0.625.

The scalar bound follows by decomposing the dense output into the weighted
means over retained and omitted tokens. When retained mass is m, the error is
at most (1 − m) times the range of the values. This bound concerns one
renormalized weighted mean, not end-to-end accuracy. The selector ranks
after scoring all tokens and is an oracle illustration, not DisSparse's
block selection, histogram kernel, scheduling, token relocation or speed.
No model weights or serving benchmarks are involved.

CPython 3.14.5, standard library only. From this directory:

    python3 -m unittest -v
    python3 demo.py | diff -u sample_output.json -

The fixtures are deterministic. The randomized bound test fixes seed 20261201.
