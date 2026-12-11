# Crossed color projection and class head

On the 500 original CIFAR-10 fitting images, switching from the
quadratic columns head to the additive kernel head reduced the
trained-minus-random advantage by 2.40 to 3.20 percentage points.
That reduction occurred with either RGB projection. Switching
projection from quadratic to radial basis function (RBF) increased
the gap by 0.20 to 0.93 points when the head stayed fixed. The head
choice accounts for the direction of the smaller gap in the
[December 9 comparison](MULTIBLOCK-KERNEL-2026-12-09.md).

## Original image accuracy

Each combined readout averages three encoder seeds on the same five
scoring folds. The quadratic columns and RBF RGB-only controls score
26.20% and 24.80%. Linear regional RGB from the prior run scores
27.20%, above every trained configuration here.

| RGB projection | Class head | Prediction only | Position margin | Random |
| --- | --- | ---: | ---: | ---: |
| Quadratic | Quadratic columns | 24.73% | 24.87% | 22.20% |
| Quadratic | Additive kernel | 23.13% | 23.40% | 23.80% |
| RBF | Quadratic columns | 25.27% | 25.33% | 22.47% |
| RBF | Additive kernel | 26.60% | 26.80% | 26.33% |

For example, with RBF residuals, the additive kernel head raises
prediction-only accuracy from 25.27% to 26.60%. The corresponding
random control rises from 22.47% to 26.33%, so the gap shrinks.
The projection-by-head interaction is +0.67 points for both
original-image trained arms.

## Trained advantage over matching random encoders

Entries are percentage points averaged over three seeds. Each
comparison pairs predictions for the same images.

| RGB projection | Class head | Trained encoder | Original | Quadrant mean | Whole-image mean |
| --- | --- | --- | ---: | ---: | ---: |
| Quadratic | Quadratic columns | Prediction only | +2.53 | +1.40 | +0.07 |
| Quadratic | Quadratic columns | Position margin | +2.67 | +1.40 | -0.13 |
| Quadratic | Additive kernel | Prediction only | -0.67 | +0.33 | +0.20 |
| Quadratic | Additive kernel | Position margin | -0.40 | +0.27 | +0.13 |
| RBF | Quadratic columns | Prediction only | +2.80 | +2.00 | +1.13 |
| RBF | Quadratic columns | Position margin | +2.87 | +2.20 | +1.27 |
| RBF | Additive kernel | Prediction only | +0.27 | +0.07 | +0.93 |
| RBF | Additive kernel | Position margin | +0.47 | -0.20 | +0.73 |

The strongest whole-image mean result still has a positive gap,
even though the input contains only three image-wide color means.
A residual can retain color that its projection misses. The two
head configurations differ in their RGB representation, residual
scaling, and classifier capacity. The experiment compares each
configuration as a whole. The images come from the encoder-fitting
panel, so accuracy on unseen images remains open.

## Reproduce the results

Use the [December 6 verified feature cache](MULTIBLOCK-READOUT-2026-12-06.md).
Follow the [declared comparison](MULTIBLOCK-CROSSED-READOUT-2026-12-10-PROTOCOL.md)
and run this command from the repository root:

```sh
PYTHONPATH=src .venv/bin/python -m experiments.run_multiblock_crossed_readout_20261210
```

The command verifies the cache and folds. It refits both projections
and heads, checks the paired counts from the two original
configurations, and writes `runs/multiblock-crossed-readout-20261210/audit.json`.
A repeat compares the new report with the saved one. The experiment
uses the feature cache without reading dataset files, checkpoints,
or the saved December 7 and 9 reports.
