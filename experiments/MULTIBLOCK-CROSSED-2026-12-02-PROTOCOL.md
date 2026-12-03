# Separate predictor and teacher input views

The December 1 audit flattened each image on both sides of the loss. Cross
the original and mean-RGB views to measure what happens when only one side
sees the original detail. Reuse the same fitting panel, fixed donors,
target slots, four masks, six frozen checkpoints, and three seed-matched
random controls.

For each model and mask, get the prediction and teacher tensors in two
forward passes per batch. Combine them in four loss cells. Within each
cell, compute the far-minus-near donor gap for each pair. Average pairs
and masks within each anchor before averaging anchors. Weight seeds
equally in each arm. Record own-image and donor losses as diagnostics.

Hold either side fixed when calculating the effect of switching the other
side from mean RGB to original input. Calculate the interaction by
subtracting the predictor effect with the flat teacher from the predictor
effect with the original teacher. Compute fractions of anchors with
positive effects after averaging masks and pairs. These contrasts measure
a change in Smooth L1 on the supported fitting panel.

Pin the December 1 anchor support, donor offsets, and both same-view
loss tensors for every seed and arm before scoring. Require exact
reproduction on the original CPU runtime. The mixed cells compare
outputs from different input views. Interpret them as perturbation
diagnostics on the same model.

From the repository root with local CIFAR files and checkpoints, run

```sh
PYTHONPATH=src python -m experiments.run_multiblock_crossed_20261202 --preflight
PYTHONPATH=src python -m experiments.run_multiblock_crossed_20261202
PYTHONPATH=src python -m experiments.run_multiblock_crossed_20261202 --replay
```

Replay requires the pinned metadata and local scalar cache. It skips
image loading, checkpoint reopening, and forward passes. Keep the cache
under the ignored run directory. Publish the aggregate report and
protocol fingerprints. [Machine declaration](multiblock-crossed-protocol-20261202.json)
