# A target-block position margin on fixed fitting rows

The position-margin variant scored **25.60%** with quadrant features versus
**25.40%** for prediction-only training. Matching random quadrants scored
25.20% and regional RGB scored **27.20%**. Across 1,500 seed-row comparisons,
the variant recovered 10 predictions and regressed seven relative to
prediction-only training. The same 500 rows appear in each seed.

| Frozen source | Global mean | Quadrant means |
| --- | ---: | ---: |
| Prediction only | 23.93% | 25.40% |
| Position margin | 24.13% | 25.60% |
| Seed-matched random encoder | 24.40% | 25.20% |
| RGB statistics | 20.80% | 27.20% |

| Seed | Prediction-only quadrant correct | Position-margin quadrant correct | Recovered | Regressed |
| --- | ---: | ---: | ---: | ---: |
| 29 | 125/500 | 125/500 | 2 | 2 |
| 31 | 133/500 | 134/500 | 2 | 1 |
| 37 | 123/500 | 125/500 | 6 | 4 |

The [protocol](MULTIBLOCK-POSITION-2026-11-25-PROTOCOL.md) was committed at
`be0f301` before training or scoring. Each pair shared initialization,
mask schedule, actual image order and predictor geometry for 96 updates.
The variant added a term that encourages each prediction to be closer to its
matching teacher token than to the corresponding token in the next block.

An image-access audit counted 3,804 training-partition reads across the
initial training and scoring run. Replay reproduced the aggregate with
encoder training disabled and reread exactly the 500 fitting rows for each
seed to refit its ridge heads. Neither run indexed validation or test images.
The prior validation exposure receipt kept its original hash.
[Aggregate results](multiblock-position-results-20261125.json)

One to four fitting images per seed also appeared in encoder training. The
margin may reward location cues, and it adds work despite matching predictor
tokens. The small fitting-fold difference leaves independent performance
open. The official test set remains reserved.

The new code keeps exact source and runtime checks. To reproduce the November
18–20 studies, use their historical package sources from `628a475` with the
original runtime and local inputs.
