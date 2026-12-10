# Regional RGB kernel comparison protocol

Use the [December 6 frozen cache](MULTIBLOCK-READOUT-2026-12-06.md) and
its original 500 fitting images, three frozen views, and five stratified
classifier folds. Use the same prediction-only, position-margin, and
matching random encoders at all three seeds. The command checks the
tensor fingerprints, labels, folds, and original linear RGB counts.

## Fit the nonlinear RGB control

For each fold and view, standardize the 24 regional RGB statistics
using the means and population standard deviations of its fitting
rows. Use scale 1 for standard deviations below 0.000001. The radial
basis function (RBF) kernel is exp(-d² divided by b). Here d is the
Euclidean distance between standardized rows, and b is the lower
median of the positive squared distances between distinct fitting-row
pairs. Center the kernel using the fitting Gram matrix and scale to
mean fitting diagonal 1. If all fitting rows have identical RGB
statistics, use the zero kernel.

Fit kernel ridge regressions in float64 with an unpenalized target
mean and diagonal penalty n times alpha, for n fitting rows. Use
alpha 0.01 to predict each frozen embedding from RGB. Use the same
projection to form residuals for the fitting and scoring rows. The
fitting residuals use in-sample predictions from this projection.

Center the residuals on the fitting mean. Scale their linear kernel to
mean fitting diagonal 1. Use a zero kernel when the mean diagonal is
below 0.000000000001. Add the residual kernel to the RGB kernel for the
combined readout. The RGB contribution is identical in both kernels.
Fit class heads against one-hot labels at alpha 0.1. Score RGB alone and
each combined head. Compare every trained combined head with the
matching random one on identical rows.

## Scope

This is a fitting-panel diagnostic with declared settings. The sum
kernel changes classifier capacity, and the fitted residuals can
retain color that the RBF projection misses. The flat RGB views give
color-only controls. Validation and test images stay reserved.
