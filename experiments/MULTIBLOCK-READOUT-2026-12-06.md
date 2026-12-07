# Frozen quadrant readouts retain class signal from average color

On the November 25 fitting folds, a ridge head fitted to whole-image
mean-RGB features reached about 20% for both trained encoders and 20.13%
for their seed-matched random encoders. With separate means for each
quadrant, the prediction-only encoder reached 23.60%, matching the
regional RGB control. The position-margin encoder reached 23.07%.

## Fitting-fold accuracy

Each encoder uses the same five folds of 500 CIFAR-10 fitting images.
The trained and random columns average three matched seeds. Regional RGB
uses the shared rows and folds once.

| Scoring view and head | Prediction only | Position margin | Matching random | Regional RGB |
| --- | ---: | ---: | ---: | ---: |
| Original, original head | 25.40% | 25.60% | 25.20% | 27.20% |
| Quadrant mean, original head | 22.67% | 22.47% | 20.53% | 18.20% |
| Quadrant mean, same-view head | 23.60% | 23.07% | 22.67% | 23.60% |
| Whole-image mean, original head | 17.40% | 17.53% | 17.87% | 14.40% |
| Whole-image mean, same-view head | 19.80% | 19.73% | 20.13% | 18.40% |

Refitting on each altered view improved all four group averages in
the table. Accuracy fell for five individual encoder and view pairs.
Original-head transfer also changes the feature
distribution presented to the original normalization and weights. The
same-view rows measure what a fitted linear head can recover on these
folds under each input condition.

Flattening each quadrant retains its three channel means and discards
texture, contrast, and within-quadrant layout. Flattening the whole
image retains three values. Nonlinear features and fixed positions can
change how readily a linear head reads those values. Repeating mean RGB
columns in the regional control changes its regularization relative to a
three-column classifier. The panel and checkpoint selection are shared
across views and these scores cover fitting images. Independent embedding
quality and a benefit from adding the position margin remain open.

## Verification and replay

The experiment verified six checkpoints and recreated three matching
random encoders. The classifier fold digest and every original-view
correct count matched November 25. The access check recorded exactly
500 fitting image reads and zero validation or test image reads.
Replay matched the aggregate with image indexing and encoder inference
disabled. Replay still verifies local CIFAR metadata and refits ridge
heads. Independent fold loops matched all 50 source and head scores.

[Protocol and commands](MULTIBLOCK-READOUT-2026-12-06-PROTOCOL.md) ·
[Aggregate scores](multiblock-readout-results-20261206.json)
