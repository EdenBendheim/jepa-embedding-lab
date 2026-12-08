# Regional RGB residual readout protocol

Use the verified [December 6 readouts](MULTIBLOCK-READOUT-2026-12-06.md)
from the November 25 prediction-only, position-margin, and random
encoders. Keep the original, quadrant-mean, and whole-image mean RGB
views. Use all 500 encoder-fitting rows and their original five
stratified folds. The run verifies the cache identity, label order,
feature tensor digests, fold assignments, and prior linear RGB counts.

## Fit the controls

The linear RGB basis has six statistics per quadrant. These are the
mean and population standard deviation of each channel. The quadratic
basis adds the squares of all 24 statistics and the three pairwise
products of the channel means within each quadrant. It has 60 columns.

For each held fold, fit a ridge projection from the quadratic RGB basis
to each 128-column ordered quadrant embedding. Set its alpha to 0.01.
Subtract the RGB prediction from the embedding, using the same fitted
projection for the training and scoring rows. Fit the class ridge heads
with alpha 0.1 on the fold complement. Score linear RGB, quadratic RGB,
the embedding residual, and quadratic RGB concatenated with the residual.
Compare the combined outputs with quadratic RGB alone and with the
combined output of the random encoder for the same seed and view.

## Interpret the tests

A residual can encode color relationships outside the quadratic basis.
The two flattened views retain only regional or whole-image mean color.
Any improvement on those views shows what these readouts can do with
color alone. The original-view comparison measures the performance of
the specified ridge models on encoder-fitting rows. Reserve validation
and test data, keep the encoder weights frozen, and do not tune the
projection or classifier penalties on these outcomes.
