# Delta sources versus cumulative states

Luo, Cai and Hu, [Delta Attention Residuals](https://arxiv.org/abs/2605.18855v1) (May 13, 2026 preprint), compare routing over a running state with routing over individual sublayer contributions. This original toy isolates the choice of sources at one token and routing site. It applies the same fixed query and RMS-normalized keys to both cases, and reads unnormalized values. The four synthetic updates are (+1,0), (−1,0), (0,+1) and (0,−1), starting from (0,100). There is no random seed.

With cumulative snapshots, the large shared coordinate makes the normalized keys nearly parallel, so the first source gets about a quarter of the mass. With individual deltas it gets about 97%. The mixtures below are not directly comparable as full hidden states: in the paper’s additive delta variant the retrieved delta would be added to the current residual stream. The toy does not train a model, reproduce the architecture or show a general accuracy or speed gain.

Reference: CPython 3.14.5, standard library only.

```sh
python examples/delta_source_routing/demo.py
python examples/delta_source_routing/demo.py --test
```

```text
states: first=0.258, mixture=(0.258, 100.247)
deltas: first=0.972, mixture=(0.972, 0.000)
```
