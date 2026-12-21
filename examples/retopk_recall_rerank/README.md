# ReTopK: a similar query can miss the best key

Recall cached key indices from nearby queries, union them with a recent
window, and rerank using the current query's dot products. The appended
key is available via the recent window, but an older key omitted by the
cache can still be the global winner. Here cosine similarity is 0.995037.
Reuse scores three keys and returns (3, 0); the stricter threshold
triggers an exact four-key scan and returns (2, 3).

Run `python3 model.py` (tested on CPython 3.12.16; standard library only).
The five assertions cover cached support, exact candidate reranking,
recent-window rescue, threshold fallback, and merging two supports.
`python3 model.py | diff -u output.txt -` checks the saved output.

This is a fixed synthetic selector example, not attention output, a timed
benchmark, or a full reproduction. It omits periodic refresh, cache
lifecycle, batching, and model-quality measurements. The candidate-count
guard in this toy is not a claim about the paper's exact policy.
[Yao et al., July 2026, §4](https://arxiv.org/html/2607.27692v1).
