# Regional color matching trades off whole-image similarity

Matching quadrant RGB means and standard deviations increased the
position-margin model’s own-image gap from 0.01794 to 0.02768 on the same
500 fitting images. Prediction-only training showed a similar increase.
The new donors were closer in quadrant statistics, while their average
whole-image color distance rose from 0.0221 to 0.0469. Only 15.5% of donors
overlapped between these matching rules.

| Donor selection rule | Global mean RMS | Quadrant mean RMS | Quadrant moment RMS |
| --- | ---: | ---: | ---: |
| Whole-image mean RGB | 0.0221 | 0.1249 | 0.1122 |
| Quadrant mean RGB | 0.0408 | 0.0687 | 0.0781 |
| Quadrant means and standard deviations | 0.0469 | 0.0768 | 0.0677 |

Compare values within a distance column. RMS distances use per-coordinate
intensities in [0, 1]. Each row has five donors per fitting image. The
most-used donor appeared 11, 16, or 19 times, respectively.

| Frozen model | Global mean gap | Quadrant mean gap | Quadrant moment gap | Shuffle change on moments |
| --- | ---: | ---: | ---: | ---: |
| Prediction only | 0.01791 | 0.02292 | 0.02809 | +0.00150 |
| Position margin | 0.01794 | 0.02270 | 0.02768 | +0.00147 |
| Matching random | −0.00121 | −0.00051 | 0.00025 | +0.00004 |

Gaps are donor minus own-image Smooth L1 errors across four masks and three
seeds. The shuffle keeps each patch in its original quadrant, preserves the
color descriptors, and reuses each anchor’s donors. Both trained models show a
small increase in their gap after shuffling. The changes describe the response
to this perturbation on the fitting panel.

The predeclared audit reopened six verified checkpoints and exactly
reproduced the earlier global condition within the declared numerical
tolerance. An index audit confirmed 500 fitting-image reads and zero
validation or test image reads. Scalar cache replay reproduced the report
with dataset construction, model loading, inference, and training disabled.
[Protocol](MULTIBLOCK-REGIONAL-2026-11-30-PROTOCOL.md) ·
[Aggregate results](multiblock-regional-results-20261130.json)

The donor sets trade off global and regional similarity, so the larger
regional gap has multiple possible explanations. The shuffle changes both
teacher and predictor inputs. The same fitting rows recur across seeds
and independent classification quality remains open.
