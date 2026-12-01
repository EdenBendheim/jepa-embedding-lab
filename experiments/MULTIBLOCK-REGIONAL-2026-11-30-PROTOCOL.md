# Regional color matching and within-quadrant layout

Use the November 28 fitting selection, six frozen checkpoints and three
seed-matched random models. Keep all four target masks and inference batches
of 20. For each of the 500 anchors, independently select five non-self donors
under three Euclidean distances. Use whole-image RGB means, ordered quadrant
RGB means, and ordered quadrant RGB means plus population standard deviations.
Use the same [0, 1] intensity units for each coordinate and break ties by the
original fitting row order.

The primary outcome is the original-view own-image Smooth L1 gap with
quadrant moments matched. Compare it with global mean and quadrant mean
matching. Reproduce the global mean gaps, own losses, positive fractions and
donor distance summaries from November 28. Report the distance of each donor
set under each metric as RMS per coordinate, plus set overlap and reuse.

Score a second view after independently permuting whole 4×4 patches within each
quadrant using seed 3002 and the fitting row ID. Verify that all three color
descriptors are preserved and reuse the original donor groups. Apply the shuffle
to both predictor inputs and teacher images. Report the paired change in each
row’s gap after averaging across masks.

The three nearest-neighbor sets are selected independently. They can trade
global similarity for regional similarity. The results describe this fitting
panel under the declared matches and perturbation. Donors can recur across
anchors, and the same rows recur across seeds. Outcome gaps cannot establish
independent classification quality.

Run the pinned protocol from the repository root. The original run reads the
fitting images and verifies the frozen checkpoints. Replay regenerates the
report from the local scalar cache.

```sh
PYTHONPATH=src .venv/bin/python -m experiments.run_multiblock_regional_20261130 --preflight
PYTHONPATH=src .venv/bin/python -m experiments.run_multiblock_regional_20261130
PYTHONPATH=src .venv/bin/python -m experiments.run_multiblock_regional_20261130 --replay
```

[Machine-readable protocol](multiblock-regional-protocol-20261130.json)
