# Audit regional target swaps on common whole-image color support

Use the same 500 CIFAR-10 fitting rows, six November 25 checkpoints, three
matched random encoders, and four masks as the November 30 audit. Keep
validation and test reserved. Build pairs without model scores or labels.
Match five distinct near/far pairs per anchor and retain the same anchors,
pair order, masks, and target coordinates for every model and view.

For each anchor, sort eligible donors into whole-image RGB RMS bins of width
0.01. Include distances at or below 0.05 and assign exact bin boundaries
to the higher bin using the floor of distance divided by bin width.
Within each bin, sort donors by RMS distance over each quadrant's RGB
means and population standard deviations. Break ties by the original
fitting-panel order. Pair the closest regional donor with the farthest,
then the next closest with the next farthest. Start with the lowest
whole-image bin and keep the first five disjoint pairs. An anchor with
fewer than five pairs is out of support. Its image can still be a donor
for another anchor.

Report far-minus-near Smooth L1 after averaging masks, pairs, and anchors,
with equal weight per seed in arm means. Also report donor-minus-own gaps,
donor reuse, overlap in donor class, class support, and residual whole-image
differences by radius and signed channel offset. Score the original image,
the November 30 within-quadrant shuffle, and the existing flat mean-RGB view
with the same pairs. The flat control preserves whole-image differences and
removes regional structure. View contrasts change both the predictor input
and teacher input.

Report two sensitivity analyses. Keep pairs with an absolute difference in
whole-image RMS distances of at most 0.0025, or keep pairs with the same
donor class. Report each subset and its counts independently. Average the
eligible pairs per anchor, then average anchors with at least one eligible
pair. Report class-balanced means across represented anchor classes.

Run from the repository root with the verified local CIFAR files and prior
experiment metadata in place.

```sh
PYTHONPATH=src python -m experiments.run_multiblock_caliper_20261201 --preflight
PYTHONPATH=src python -m experiments.run_multiblock_caliper_20261201
PYTHONPATH=src python -m experiments.run_multiblock_caliper_20261201 --replay
```

Preflight verifies source pins, metadata, model provenance and the mask
schedule. The bounded cache stores scalar losses and matching diagnostics
under the ignored run directory. Replay requires pinned metadata and checks
the cache without reading dataset images or reopening checkpoints. Publish
only aggregate diagnostics. [Machine declaration](multiblock-caliper-protocol-20261201.json)
