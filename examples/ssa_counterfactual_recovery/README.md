# State Space Attention: a missing chunk cannot receive ordinary read credit

Ege Çakar and Cengiz Pehlevan, *State Space Attention: Learning Context-Dependent Memory Retention*, November 25, 2026 preprint, [§3.2 and Appendix A](https://arxiv.org/html/2611.33625v1#S3.SS2). The paper's recovery procedure replays selected failed training examples with a discarded chunk protected against eviction, retaining the original capacity. A successful alternative can supply credit for keeping the chunk. A read of the original hard state cannot directly evaluate a missing chunk.

Our toy uses one scalar value per chunk, fixed retention priorities, and supplied positive softmax masses (the exponential of final-query logits). The final read is their weighted mean. When A, B and C arrive, only two can be retained. The baseline discards A (keep priority 0); B and C have values 0, so its output is 0. Forcing A to survive displaces B and yields 9/(9+1) = 0.9, satisfying the toy acceptance criterion, with no increase in capacity. A second fixture requires both A and D to survive: either individual replay reaches only 1/2, but the joint protected control reaches 1. This counterexample concerns single-candidate acceptance, not a claim about all of the paper's recovery search, losses or training.

The intervention uses knowledge from the completed training example. It is not a causal inference policy that can magically recover lost data; each replay reads the original inputs again. We use fixed priorities and exact rational attention, not a learned scorer, straight-through gradient, LLM, latency benchmark or full-paper reproduction. No real data, GPU or third-party packages.

CPython 3.14.5 locally; CI Python 3.12. From this directory:

```sh
python -m unittest -v demo
python demo.py | diff -u expected.tsv -
```

The six tests cover hard eviction, same-capacity recovery, temporal access, a joint-credit counterexample, success gating and invalid inputs.
