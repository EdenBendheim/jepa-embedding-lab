# Frozen encoder transfer after moving patches within quadrants

The December 13 experiment found that regional RGB and edges inside
patches give the same readout before and after moving 4×4 patches within
quadrants. This comparison asks whether frozen encoders add class signal
to that baseline and whether the added signal transfers across the same
patch permutations.

Use all 500 original CIFAR-10 fitting rows, the original five folds and
ridge penalty 0.1. Compare the prediction-only and position-margin
encoders with their same-initialization random encoders for all three
November 25 training seeds. Append each encoder's four ordered mean
quadrant embeddings to the same RGB and within-patch edge features. Keep
the RGB plus pooled-edge classifier as an additional reference.

Score original features out of fold, apply each original fold head to
the corresponding shuffled rows, and fit a second set of heads within
each shuffled view. Use the December 13 shuffle seeds 3002, 3003 and 3004.
Report paired correct counts, recoveries and regressions against the
within-patch baseline and matching random additions in each view.
Summarize the three shuffles as a range on the same images.

Reuse the original and seed-3002 encoder values from December 11.
Verify both new shuffles against the pooled-edge tensors from December
13 before using their encoder features. Save the new feature cache and
ridge heads locally for replay. Compare both low-level baselines to the
December 13 report. Every row used for extraction or scoring belongs to
the existing fitting panel. Independent generalization and the cause of
any shuffle sensitivity remain open.
