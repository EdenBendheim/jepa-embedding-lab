# Compare frozen class readouts under color-only inputs

Use the 500 fitting rows and six frozen checkpoints from the November 25
position pilot. Include the three seed-matched random encoders and
the regional RGB control. Retain the same row order, five stratified
folds, fold seed 29, batch size 16, and ridge alpha 0.1. Keep validation
and test images reserved.

Score three views of the same images.

| View | Input to the frozen context encoder | Regional RGB control |
| --- | --- | --- |
| Original | All pixels | Per-quadrant channel means and population standard deviations |
| Quadrant mean | One constant RGB value per quadrant | Per-quadrant means and zero standard deviations |
| Mean RGB | One constant RGB value per image | Whole-image means repeated in all quadrants and zero standard deviations |

Use the original float patch transform. Keep fractional color means
through the encoder. Pool context tokens into four ordered quadrants
and concatenate their means. Preserve the feature widths and the ridge
recipe across views. Repeated RGB columns change the effective ridge
penalty relative to a separate three-column mean RGB classifier.

Reconstruct each original ridge head on the complement of its scoring fold.
Apply the same head and normalization to the altered views. Fit separate
same-view heads on the same fold complements with the same alpha. The first
comparison measures transfer under a changed feature distribution. The second
measures how well a linear head reads the altered features. Compare the
same-view scores with both the seed-matched random encoder and regional RGB.

Verify original quadrant correct counts and fold hashes against the November
25 report for every seed. The study uses the fitting panel even when each
linear head scores rows outside its own fold. View changes alter several
image cues together. Flat features can encode nonlinear transforms of the
retained color values.

From the repository root with the pinned inputs and source checkpoints, run

```sh
PYTHONPATH=src python -m experiments.run_multiblock_readout_20261206 --preflight
PYTHONPATH=src python -m experiments.run_multiblock_readout_20261206
PYTHONPATH=src python -m experiments.run_multiblock_readout_20261206 --replay
```

Preflight verifies source pins and checkpoint receipts before image indexing.
The first run saves aligned frozen features in the ignored run directory.
Replay verifies the cache against CIFAR metadata, refits ridge heads locally,
and skips image indexing and model inference. Publish only aggregate counts.
[Machine declaration](multiblock-readout-protocol-20261206.json)
