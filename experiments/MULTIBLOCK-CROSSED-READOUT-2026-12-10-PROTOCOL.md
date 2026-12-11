# Crossed color projection and class head protocol

Use the same frozen features, encoder seeds, views, 500 CIFAR-10
fitting images, and five folds as the [December 7 quadratic
study](MULTIBLOCK-RESIDUAL-2026-12-07.md) and the [December 9 radial
basis function (RBF) study](MULTIBLOCK-KERNEL-2026-12-09.md).

## Score four configurations

Keep the projection penalty at alpha 0.01 and the class penalty at
alpha 0.1 in every cell. Fit the RGB projection, residual
normalization, and class head inside each scoring fold's complement.
Predict the embedding from RGB with either the quadratic basis or
the RBF kernel. Subtract the prediction to form each residual.

Classify each residual with both heads. One head fits a ridge classifier
on the 60 quadratic RGB columns concatenated with residual columns.
The other adds a normalized linear residual kernel to the RBF RGB
kernel and uses kernel ridge to classify. Reuse each head's RGB-only
control for both projection choices. The original quadratic and RBF
pairings must reproduce their earlier paired counts by seed, view,
and class.

For each cell, subtract the matching random encoder's correct count
from the trained encoder's correct count. Compute the change in this
gap after switching projection at each fixed head and switching head
at each fixed projection. The interaction is the projection effect
with the additive kernel head minus the projection effect with the
quadratic columns head. Compute these contrasts in correct counts
before converting to percentage points.

## Interpret the contrasts

The two projection methods use different color transforms. The head
configurations differ in their color representation, residual scaling,
and capacity. Treat each factor as the full configuration. The
flattened views contain only color, and the original-view residuals can
retain color as well. Keep validation and test images reserved.
