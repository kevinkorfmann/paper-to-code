# Near and far pages can benefit from different summaries

An original, one-head illustration of the two-level selector in
[Wang et al., Near–Far Attention, §III-C (Nov. 23, 2026)](https://arxiv.org/html/2611.30554v1#S3.SS3).
At equal budgets, score one page per region, then pool and rank its tokens
by their actual query–key dot products. The protected token counts against
the final budget. Deterministic ties prefer the lower token ID.

For the query (1,1), a far page has token logits 10 and −8. A mean score
of 1 hides its strongest key, while its signed extrema score is 10.
A near page contains keys (8,−5) and (−5,8): its coordinatewise upper bound
is 16 even though neither key has a logit above 3. Mean scoring in the near
region instead selects the page with two logits of 6.

| Page scoring | Final token IDs | Mass in original dense softmax |
| --- | --- | ---: |
| Near mean, far MinMax | 0, 1, 5 | 0.912203 |
| Mean in both regions | 0, 5, 6 | 0.102464 |
| MinMax in both regions | 0, 1, 7 | 0.867433 |

The reported mass is measured using the original dense denominator and
scaled logits, not the renormalized sparse attention or its value outputs.
This constructed input illustrates why both a mean and a loose upper bound
can misrank a page. It does not show that the regional choice always wins.
Fixed synthetic keys replace the model. There is no prefill gate, coordinate
compression, multihead pooling, partial-page logic, or latency benchmark.

No dependencies or random seed. Run with CPython 3.12+ from this directory:

```sh
python -m unittest discover -v
python demo.py | diff -u sample_output.json -
```
