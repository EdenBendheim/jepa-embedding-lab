# The regional donor gap depends on the teacher input

The trained models retained a regional donor gap of about 0.046 Smooth L1
when the predictor saw flat mean RGB and the teacher saw the original
image. Flattening the teacher instead reduced the gap to about 0.0013.
This separates two input changes that happened together in the December 1
audit. [Earlier results](MULTIBLOCK-CALIPER-2026-12-01.md)

## Crossed results

The table shows far-donor error minus paired near-donor error. Each
configuration uses the same 2,075 pairs on 415 fitting anchors, four
masks, and three matched seeds. Each donor pair shares a whole-image
mean-RGB distance bin. Its two donors differ in quadrant color and
contrast statistics.

| Predictor input | Teacher input | Prediction only | Position margin | Matching random |
| --- | --- | ---: | ---: | ---: |
| Original | Original | 0.04181 | 0.04177 | −0.00128 |
| Mean RGB | Original | 0.04621 | 0.04624 | −0.00166 |
| Original | Mean RGB | 0.00128 | 0.00122 | −0.00024 |
| Mean RGB | Mean RGB | 0.00125 | 0.00127 | −0.00026 |

At a fixed original predictor input, switching the teacher from mean RGB
to original adds 0.04054 to the prediction-only gap. With a flat predictor,
the same switch adds 0.04496. The difference between those changes is
−0.00442 when computed as the original-predictor effect minus the
flat-predictor effect. The position-margin arm shows nearly the same
changes. These conditional effects describe Smooth L1 on the fitting
panel.

The gap measures how the two donor groups score relative to each other.
In the prediction-only cell with flat prediction and original targets, the
own-image error averages 0.14524 while the near and far donor errors average
0.14066 and 0.18687. That comparison illustrates how the donor gap can
stay large when the prediction scores a near donor better than its own
target.

Several details limit the interpretation. A mixed cell compares tensors
produced from different input views. Flattening removes all variation
beyond whole-image mean RGB, including fine detail and regional statistics.
The audit measures sensitivity of the loss on one fitting panel.
Downstream classification and any benefit from the added margin
remain separate evaluation questions.

## Verification and replay

The run recovered the exact December 1 support, donor order, and all 18
same-view scalar tensors. It indexed each of the 500 fitting images
once, with zero validation and test image reads. The replay produced
the same report with image access, checkpoint loading, and inference
disabled. An independent calculation checked the 36 model and view
cells and 45 within-model effects.

[Protocol and commands](MULTIBLOCK-CROSSED-2026-12-02-PROTOCOL.md) ·
[Aggregate results](multiblock-crossed-results-20261202.json)
