# Patch interior and boundary edge protocol

Use the same 500 CIFAR-10 fitting images and five classifier folds as
the [December 11 experiment](MULTIBLOCK-EDGES-2026-12-11.md). Verify the
original regional RGB and pooled edges against that run's cache.
Shuffle intact 4×4 patches within each 16×16 quadrant at seeds 3002,
3003, and 3004. Seed 3002 must reproduce the cached shuffle.

## Split the edge statistics

Use the existing grayscale transform. For horizontal and vertical
differences, a neighbor pair crosses a patch boundary when its column
or row changes patches. For a diagonal, count a pair as crossing if it
changes patch row, patch column, or both. Divide diagonal differences
by the diagonal step length and pool both directions. In each quadrant,
compute mean absolute differences and root mean squared differences
separately within and across patches.

Each direction contributes two values to each group. Horizontal and
vertical directions each have 192 interior and 48 crossing pairs.
The diagonals have 288 interior and 162 crossing pairs. Each group
has 24 columns across the four quadrants. Verify unchanged regional
RGB and interior statistics on all shuffles before reusing their
original values.

## Compare the classifiers

Use ridge alpha 0.1 on identical fitting and scoring folds. Compare
regional RGB alone and RGB with pooled edges, interior edges,
boundary edges, or both edge groups. Fit each original head once,
score each shuffled view with that head, and fit another head to
each shuffled view. Compare each readout with RGB on matched rows.
Measure the added contribution of each group when the other is
included. Report the range and mean across the three permutations.

Reproduce the December 11 RGB and RGB-plus-pooled-edges results in
full at seed 3002. The shuffles preserve patch interiors and can
create boundary edges. The split readout also has more columns than
the pooled readout. All comparisons use fitting images and share
rows across permutations. Keep the December 12 validation scores and
the official test split reserved.
