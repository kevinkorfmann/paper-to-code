# Delta-Softmax: page survival is not attention mass

Based on Guo et al., *Delta-Softmax Attention: Unbounded Recall with
Key-Selective Erasure and Constant-Memory Scaling*, [arXiv v1, Dec 13 2026,
§2.1–2.2 and Appendix A.3](https://arxiv.org/html/2612.20844v1).
This is original educational code for the scalar special case of their
page-level log-survival recurrence. It is not the authors' implementation.

For each completed page, each subsequent erasure query subtracts

    beta * gamma * (max(0, cosine - margin) / (1 - margin))**2

from the page's log survival. Nonmatching queries at or below the margin
have exactly zero effect; a page with a zero write gate also takes no
decay. The current (unclosed) page remains unmodified. Add log survival to
the content logit before softmax.

In our selected three-page read, hot and cold pages start with log survival
zero; both see four post-closure erasure queries with beta=log(10),
gamma=0.5, and margin=0.8. The hot page's erasure similarity is 1 and the
cold page's is 0.6, so their survival multipliers become 0.01 and 1.
The current page has multiplier 1. The hot page has scalar value 1 and
the other two value 0. With hard cutoff 0.02:

| Content logits (hot, cold, current) | Soft output | Hard output |
|---|---:|---:|
| (0, 0, 0) | 0.004975 | 0 |
| (log(1000), 0, 0) | 0.833333 | 0 |

This directly illustrates why a survival cutoff by itself does not give
a uniform bound independent of query logits. The paper's Appendix A.3
bound uses removed attention mass, itself bounded with factors involving
the number of removed tokens and content-logit differences. Here, the
boosted logit is a deliberately hand-set stress case, not an assertion
about the paper's trained model or QK normalization. Other intermediate
pages are not part of this selected scalar read. We do not reproduce the
page projection, training, recurrent hybrid, eviction policy at scale,
RoPE, throughput, or LLM experiments. No GPU, external data or randomness.

CPython 3.12.16 locally; standard library only. From this directory:

```sh
python -m unittest -v demo
python demo.py | diff -u expected.tsv -
```

The six tests cover threshold/gate semantics, closure timing, selective
survival, readout, a high-logit stress case and cutoff boundary/invalid
inputs.
