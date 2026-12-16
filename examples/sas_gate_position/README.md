# SAS: where the gate goes matters

Original scalar example of the gate-position distinction in [SAS, September 11, 2026, §4.2](https://arxiv.org/html/2609.13141v1#S4.SS2). Give each historical block a softmax-normalized gate; keep the current block's gate at 1. An inner gate adds log(gate) to each token's attention logit before softmax. An outer gate instead scales its value, leaving the attention probabilities as they were.

This fixture gives each block one token and sets the three attention logits to zero. The two historical gates are 0.5 each. Inside the softmax the current token gets half the probability, because the three unnormalized weights are 0.5, 0.5, and 1. Outside it, the current token keeps its original one-third probability. The values [0, 0, 1] let the readout expose this difference directly. Shifting all history scores equally leaves their normalized gates unchanged.

From the repository root, with CPython 3.14.5 and no dependencies:

1. `python -m unittest examples.sas_gate_position.test_demo -v`
2. `python -m examples.sas_gate_position.demo` (compare with [sample.txt](sample.txt)).

This uses finite hand-set scalar inputs and a single query over visible tokens. It does not implement selector learning, top-K inference, grouped heads, GPU kernels, or a speed or accuracy benchmark.
