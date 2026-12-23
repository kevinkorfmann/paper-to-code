# AttnEx: allocating index heads by coverage

Given synthetic measurements of the dense attention mass retained by each layer's indexer, compare tested head counts of 2, 4 and 8. Drop intermediate counts when marginal gain per head increases, then repeatedly advance the layer with the highest available gain per added head. The toy assumes monotone integer percentage coverage and breaks ties by first layer.

The full reference totals 185 percentage points across two layers. A summed loss budget of 5 gives a target of 180 (90% mean); greedy uses 12 heads at 92.0% mean versus 16 heads at 92.5%. A second fixture shows why discrete steps can overshoot: 12 greedy heads give 17 points, although 10 can meet the 12-point target.

Run `python3 model.py` (verified on CPython 3.12.16; no dependencies). It runs five checks and prints the contents expected in `output.txt`. This covers the offline allocator, not calibration, score computation, kernels, GPU speed or model quality.

[AttnEx, December 2026, §3.3](https://arxiv.org/html/2612.01233v1#S3.SS3)
