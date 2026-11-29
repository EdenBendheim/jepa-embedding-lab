# Color-matched teacher donors

The November 26 frozen audit found a large own-image matching gap on flat
mean-RGB images. This follow-up keeps the original images and compares the
aligned teacher targets against targets from images whose average colors
are close to the anchor.

Use the original 500 CIFAR-10 fitting rows, all six November 25 checkpoints,
and the three matched random encoders. Reuse the four November 26 masks,
with the same coordinates across donors and each patch targeted once. For
each anchor, choose five non-self donors nearest in Euclidean mean RGB
distance, five at random without replacement using seed 2801, and five
farthest. Sort ties by fitting row order. A donor can recur across anchors.
Use these same donor groups for all models, masks, and views.

The primary comparison is the per-anchor mean Smooth L1 gap between
near-donor and own-image teacher targets on the original view. Report the
random and far gaps, fractions of positive per-anchor gaps after averaging
over masks, and the corresponding gaps on the flat mean-RGB view. Check
the mean and 90th percentile donor distances for all three groups.

The experiment controls average channel values approximately. Contrast,
color layout and other image statistics can still differ. Both views reuse
the same fitting rows across three seeds. Results describe target matching,
with independent classification evaluation left open.

The machine-readable protocol pins experiment code, masks, checkpoint
receipts, and the fitting selection. [Protocol data](multiblock-color-protocol-20261128.json)

```sh
PYTHONPATH=src .venv/bin/python -m experiments.run_multiblock_color_20261128 --preflight
PYTHONPATH=src .venv/bin/python -m experiments.run_multiblock_color_20261128
PYTHONPATH=src .venv/bin/python -m experiments.run_multiblock_color_20261128 --replay
```

The first scoring pass validates the original runtime and model weights.
Replay validates the ignored scalar cache and regenerates the report
without image or checkpoint reads. Images, weights, donor IDs and
row-level losses stay local.
