# Exact softmax head fusion can increase the number of entries

An original scalar demo of §III of [Usami et al., *Exact Fusion of Softmax Attention Heads Can Require Exponentially Many Atoms*](https://arxiv.org/html/2611.02943v1#S3), preprint dated November 2, 2026.

Each coordinate head has two entries, keys 0 and 1 with values 0 and 1. The sum of its outputs is the sum of coordinate sigmoids. For a fused head covering d coordinates, make one key for each binary d-vector b and give it value sum(b). Its softmax logit is q dotted with b. The product of the original denominators equals the sum of the fused weights, because expanding it selects one entry from each head. The fused weighted mean therefore gives the same sum of sigmoid outputs.

For six coordinates the measured probe output is 3.540893116 with any of these layouts:

| Coordinates per head | Normalizers | Head-entry terms |
| --- | ---: | ---: |
| 1 | 6 | 12 |
| 2 | 3 | 12 |
| 3 | 2 | 16 |
| 6 | 1 | 64 |

Every layout matched the original within 1e-12 on all 64 queries from seed 61043. The code tests the construction, not the theorem that the paper proves: for this family, an exactly equivalent fixed-key single head needs 2^d entries. Counts are explicit terms, not bytes, timing, or a bound on approximate attention. Sharing KV entries across heads while keeping separate softmaxes is a different operation.

CPython 3.14.5, standard library only. From repository root:

```sh
python -m unittest discover -s examples/softmax_fusion_atoms -v
python examples/softmax_fusion_atoms/demo.py | diff -u examples/softmax_fusion_atoms/sample_output.json -
```
