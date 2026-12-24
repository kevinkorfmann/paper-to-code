# GALA: encode residuals against the cached base

Yang and Liu, *GALA: Global Amortized Latent Attention for KV Cache Compression*, Dec 6 2026 preprint, [§4.1 and Appendix A.2](https://arxiv.org/html/2612.10105v1#S4.SS1), encode stage residuals relative to a quantized shared base. This toy isolates that part of equations 4–6 with a fixed decoder and two coordinates, one shared scalar base and one residual scalar. The quantizers round to steps of 1 and 0.1, respectively (not FP8). Exact fractions are used to avoid accidental floating-point rounding in the fixture.

The base is 1.4 and its stored value 1.0; the decoder broadcasts it into two coordinates. The desired stage vector is (1.9, 1.4). The unconditioned residual in the first coordinate is 0.5, yielding (1.5, 1.0); computing the residual from the stored base yields 0.9 and (1.9, 1.0). Squared reconstruction error halves from 0.32 to 0.16. The second coordinate cannot be corrected because the residual decoder spans only the first coordinate. If base error is orthogonal to the residual axis, conditioning changes nothing in the second fixture. A quantized stage latent can introduce its own error: this example is not a universal bound on total reconstruction loss.

This is not a reproduction of GALA's FP8 codec, learned projections, cross-visit redundancy, full attention, LLM accuracy, or memory bandwidth. It illustrates the component of base error that the chosen residual subspace can correct. Hand-set vectors; no random seed required. Standard-library CPython 3.14.5, CI Python 3.12.

```sh
python -m unittest -v demo
python demo.py | diff -u expected.tsv -
```
