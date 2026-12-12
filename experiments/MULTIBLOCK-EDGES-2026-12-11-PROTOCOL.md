# Regional RGB and edge readout protocol

Use the 500 fitting images and five classifier folds from the
[December 6 readout](MULTIBLOCK-READOUT-2026-12-06.md). Reuse the
frozen original tensors and the November 25 encoder pairs. Generate
each shuffled view by reordering intact 4×4 patches inside their
original 16×16 quadrant. Use seed 3002 from the November 30 audit.
Read the fitting images once in batches of 16. The shuffle preserves
the regional RGB moments and each patch's interior. It changes
adjacency between patches and can introduce artificial edges.

## Compare the readouts

Use the 24 original regional RGB moments for both views after
verifying equality. For the edge control, transform the RGB values
scaled to [0, 1] into grayscale with weights 0.299, 0.587, and 0.114.
Within each quadrant collect the mean absolute and root mean squared
neighbor differences for the horizontal, vertical, and pooled
diagonal directions. Divide diagonal differences by the diagonal
step length. These 24 values measure local intensity changes,
including edges between adjacent patches in a quadrant.

Fit ridge heads with alpha 0.1 for RGB, edges, RGB plus edges, each
frozen encoder, and RGB plus edges concatenated with each encoder.
Use the same fixed complement rows for every head. Score original
held rows, apply the original head to the shuffled held rows, and
refit on the shuffled fitting rows. Pair frozen readouts with their
same-seed random controls and RGB plus edges. Measure the increment
from adding trained or random embeddings to RGB plus edges.

Prevent drift by verifying the pinned original feature tensors and
the previous original correct counts. Store each fitted head with
its feature view and fold fingerprints. All scores use the fitting
panel. Keep validation and test images reserved.
