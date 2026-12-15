# The same random draw can help prioritize a draft token

An original one-node illustration of [Zeng and Zanette's DICE preprint,
section 3.1](https://arxiv.org/html/2611.27891v1#S3.SS1) (November 20, 2026,
revised December 8). At temperature 1, adding independent standard Gumbel
noise to each target logit and taking the maximum draws from the target
softmax. The drafter can attempt to anticipate that winner using the same
perturbation, but only the target's logits decide the actual token.

With 8,192 trials of fixed three-token logits, one candidate picked from
draft logits alone matches 4,361 times. Using an independent perturbation
matches 3,173 times; using the target perturbation matches 7,616 times.
In each case the chosen target token is the same on each trial across
the candidate policies, so the target histogram is unchanged.

This is a hand-set one-position fixture with seed 448015, not a trained
drafter, a calibrated tree, a rejection-sampling implementation, or a
speed benchmark. A counterexample is included where the shared draw
does not make the models agree.

From repository root, CPython 3.14.5, standard library only:

```sh
python -m unittest examples.dice_shared_draws.test_demo -v
python -m examples.dice_shared_draws.demo | diff -u examples/dice_shared_draws/output.txt -
```
