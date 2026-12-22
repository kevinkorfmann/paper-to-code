# Equal attention now, different attention after an append

Original educational scalar example motivated by He & Yu,
[**Beyond Static Fidelity: Append-Observational Distortion for KV Cache Compression**](https://arxiv.org/html/2612.27765v1#S2)
(arXiv:2612.27765v1, December 17, 2026), Section II, equations (1)–(2).

At one fixed query, two historical tokens have values 0 and 1 and positive
weights exp(log 2) each. A common shift of log 4 in historical logits multiplies
both weights by 4, leaving their prefix-only output F=0.5 unchanged while
changing the partition mass D from 4 to 16. Appending a common suffix of
mass s and scalar value x mixes by (D F + s x)/(D+s). At s=8 and x=-1,
the outputs are -0.5 and 0, a difference of 0.5 despite zero prefix-only error.

For equal historical outputs F and scalar suffix value x, algebra gives the
absolute difference as

    |F-x| * |D1-D2| * s / ((D1+s)*(D2+s)).

For positive masses D1,D2, the variable part is maximized at
s = sqrt(D1*D2) (differentiate with respect to s). For equal masses or
F=x it is identically zero. This is a fixed-query, equal-output special case
of the mixing issue, not the paper's full finite-horizon AOD: actual attainable
suffix masses and queries may be constrained, and different prefix outputs
change the optimization. Rescaling the shifted state to the exact mass removes
the difference here only because the exact prefix output is already known and
equal. This does not propose a practical cache calibration method.

No model is trained, quantized, or benchmarked. Synthetic deterministic inputs;
no seed, data, GPU or third-party dependency. Uses the Python standard library.
Tested under Python 3.12.16; six unittest checks and exact output replay.

    python -m unittest -v
    python model.py

See output.txt for the recorded output. The GitHub workflow runs both checks.
