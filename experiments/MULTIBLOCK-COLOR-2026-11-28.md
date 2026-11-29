# Teacher matching with color-near images

Choosing donors with similar average RGB reduced the margin model’s
own-image matching gap from **0.2810 to 0.0179**. That is about a 94% smaller
gap on the original fitting images. The prediction-only model had almost
the same remaining gap. The random baseline’s near-donor gap was slightly
negative.

| Frozen model | Color-near gap | Random-donor gap | Color-far gap | Positive near gap |
| --- | ---: | ---: | ---: | ---: |
| Prediction only | 0.01791 | 0.28381 | 0.62421 | 66.8% |
| Position margin | 0.01794 | 0.28097 | 0.61903 | 66.5% |
| Matched random | −0.00121 | 0.00281 | −0.01048 | 48.3% |

Gaps are donor minus own-image Smooth L1 errors, in the same target slots.
Positive fractions average the four masks within each image before counting.
The three seed pairs reuse the same 500 fitting rows. Mean RGB distance
was 0.038 for near donors, 0.280 for random donors and 0.747 for far donors
on a per-channel [0, 1] scale.

On flat mean-RGB inputs, the trained near-donor gaps were 0.00721 and 0.00710
for prediction only and position margin. Donors are approximately matched,
so some average-color difference persists even on the flat inputs. Contrast,
spatial color layout and other image structure can differ. The residual and
the percentage reduction concern these donor sets and separate frozen teachers.
Independent classification performance remains open.

The [protocol](MULTIBLOCK-COLOR-2026-11-28-PROTOCOL.md) was committed at
`e6dc999` before scoring. The audit reopened six hash-verified checkpoints,
used the same donor groups across nine models and four masks, and indexed
exactly 500 fitting images. The replay reproduced the report with image access,
model loading, inference and optimizer steps disabled. The earlier exposure
record kept its hash, and validation and test images stayed reserved.
[Aggregate results by seed and arm](multiblock-color-results-20261128.json)
