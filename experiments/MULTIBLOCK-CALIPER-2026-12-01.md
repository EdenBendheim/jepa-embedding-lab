# Regional donor differences persist after matching whole-image color

Both trained models showed a far-minus-near Smooth L1 gap of about 0.042
when donors had similar whole-image RGB distances and different quadrant
statistics. The gap fell to about 0.0013 when each image retained only its
mean RGB. It changed little after a shuffle that kept patches inside each
quadrant. The position-margin and prediction-only models behaved similarly.

## Match quality

The fixed panel contained 500 CIFAR-10 fitting images. Of those, 415 anchors
supported five disjoint donor pairs each. The remaining 85 images could
still serve as donors. Each of the 2,075 pairs shared a whole-image RGB RMS
distance bin of width 0.01 and both donors fell within a distance of 0.05
from the anchor.

| Donor group | Whole-image RGB RMS | Quadrant moment RMS | Same class as anchor |
| --- | ---: | ---: | ---: |
| Regional near | 0.02406 | 0.08467 | 16.2% |
| Regional far | 0.02405 | 0.14710 | 10.6% |

The mean absolute within-pair difference in whole-image radius was 0.00311
and the maximum was 0.00970. Residual far-minus-near signed RGB offsets
averaged −0.00021, −0.00054 and +0.00209 in R, G and B. One donor appeared
32 times. Each class contributed between 32 and 49 supported anchors out
of 50 fitting examples.

## Frozen results

Each cell averages far-donor error minus its paired near-donor error over
five pairs, four masks, supported anchors, and three seeds. Positive
values mean the regional-far targets incurred higher prediction error.

| Frozen model | Original | Within-quadrant shuffle | Flat mean RGB |
| --- | ---: | ---: | ---: |
| Prediction only | 0.04181 | 0.04144 | 0.00125 |
| Position margin | 0.04177 | 0.04138 | 0.00127 |
| Matching random | −0.00128 | −0.00133 | −0.00026 |

The original-image contrast remained near 0.040 in both trained arms
under the tighter radial condition (970 pairs on 393 anchors) and with
same-class donors (271 pairs on 213 anchors). Equal weighting across
anchor classes yielded 0.04184 and 0.04180, respectively. These checks
change the weights or support of the original comparison, so they are
descriptive.

The flat and shuffle views change both teacher and predictor inputs.
The flat comparison shows that the trained contrast depends on image
content beyond the mean RGB under this perturbation. The remaining
global RGB offsets, donor reuse, and fitting-only support limit the
interpretation. The contrast does not isolate particular image features,
establish downstream accuracy, or show a gain from the margin objective.

## Verification and replay

Preflight verified the six frozen checkpoint sources, three matched
random models, earlier metadata, and fixed mask schedule. An index audit
observed one read of each fitting image and zero validation or test image
reads. The replay reproduced the report with dataset construction, model
loading and forward passes disabled. An independent scalar calculation
matched each model/view contrast and both pair filters.

[Protocol and commands](MULTIBLOCK-CALIPER-2026-12-01-PROTOCOL.md) ·
[Aggregate results](multiblock-caliper-results-20261201.json)
