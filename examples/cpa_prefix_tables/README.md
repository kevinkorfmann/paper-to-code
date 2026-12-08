# Corrective prefix attention without rescoring pair interactions

Original single-head scalar toy inspired by Moradi et al., *Look Back, Draft Ahead* ([23 November 2026 preprint, §§3.2–3.3](https://arxiv.org/html/2611.31112v1#S3.SS2)). It compares rescoring each chosen prefix directly with precomputing pair interactions and accumulating the contributions selected by the greedy walk.

Both toy prefixes end in “often.” The local-only control chooses “runs” regardless of whether the subject was “cat” or “cats.” With history, “cats” tips the choice to “run” (scores 2 vs. 1), while “cat” keeps “runs.” In the plural trace, the contribution 6 is divided by 3: one unit from each of the anchor and subject, plus the unit-mass zero-value slot. The immediate predecessor is handled by the adjacent term rather than the history term.

Fixed shortlists make the pairwise interactions available ahead of the walk. Selection still has a causal dependency on earlier choices, and table construction is not free. The fixture uses hand-set scalar energies and readouts. It does not implement a trained drafter, target verification, or a hardware performance benchmark. Local tests check direct/compiled score and path parity across 64 generated blocks, including nonzero energies; this is not a finite-precision guarantee on arbitrary hardware.

From the repository root with CPython 3.14.5, standard library only:

    python3 -m examples.cpa_prefix_tables.demo
    python3 -m unittest examples.cpa_prefix_tables.test_demo -v
    python3 -m examples.cpa_prefix_tables.demo --check-sample
