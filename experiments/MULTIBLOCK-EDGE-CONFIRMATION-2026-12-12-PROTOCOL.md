# Reserved validation of regional color and edges

The [December 11 audit](MULTIBLOCK-EDGES-2026-12-11.md) found a
5.20-point fitting-fold gain from adding edge statistics to regional
RGB. Test that primary contrast on a fresh balanced sample from the
project's fixed CIFAR-10 validation split. Validation comes from
the official training files. Reserve the official test split.

## Freeze the comparison

Use only the 500 original fitting rows of the December 11 cache to
fit each ridge classifier. Fit once on all 500 rows at alpha 0.1.
Lock the 21 heads before preparing the validation reservation.
Compare RGB, edges, RGB plus edges, nine ordered-quadrant frozen
encoders, and the nine RGB-plus-edge representations augmented
with those same encoders. Retain the three trained prediction-only,
three position-margin, and three matching random initializations.

Use 20 previously unobserved rows per class and reservation seed
20261212. Verify all pinned selection sources in the November 18
exposure history. Extend that bundle locally with the exact new
reservation and retain it even if scoring is interrupted. Require
the original fitted-head lock and observation receipt before any
validation image indexing. Check image and label order. Use
original images only, read in batches of 16.

## Report the outcome

The primary outcome is RGB plus edges minus RGB accuracy on the
same rows. Report paired recoveries and regressions. Report trained
and random encoder comparisons and their gains over RGB plus edges
as secondary diagnostics. Average encoder seeds over the same
validation rows. Make no head, feature, or penalty choices using
these validation scores. This is one balanced sample relative to
the recorded exposure history. Leave the test reserved and keep
all row-level and fitted artifacts local.
