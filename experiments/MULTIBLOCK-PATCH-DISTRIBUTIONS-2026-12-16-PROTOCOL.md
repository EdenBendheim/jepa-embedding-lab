# Patch color and texture distributions as controls for frozen encoders

The December 15 readout gained about one point by adding trained
embeddings to regional RGB and within-patch edges. This follow-up asks
whether simple summaries of individual patches account for that gain.

Use the same 500 fitting images, five classifier folds, ridge penalty
of 0.1, and shuffles 3002, 3003, and 3004. Each 16×16 quadrant contains
16 intact 4×4 patches. For each RGB channel, measure the standard
deviation of patch means and the average within-patch standard deviation.
For each of three edge directions, measure the standard deviation across
patches of each patch's mean absolute grayscale difference. Pool the two
diagonal directions inside each patch and divide by their pixel distance.
Use population standard deviations and values scaled to [0, 1].

Verify both groups are exactly equal across all shuffle views on the
fitting images. Append color alone, texture alone, or both to the
existing regional RGB and within-patch baseline. Keep the December 13
pooled-edge baseline as an additional reference. Fit new ridge heads only
on the corresponding original fitting folds. Report paired recoveries
and regressions over the within-patch baseline and the pooled-edge
baseline. The new low-level predictions apply to every shuffled view.

For the learned comparison, append each of the nine December 15 encoder
sources to the full color-and-texture control, regardless of the
low-level ablation scores. Score both original and shuffled views with
the original heads. Compare with the full low-level baseline and with the
same-seed random encoder addition. Reproduce the December 13 controls and
compare the new transfer gains with the locked December 15 gains on
identical rows. The three encoder seeds and the three shuffles describe
variation on the same fitting images. These comparisons leave the
reserved validation and official test scores outside the experiment.
