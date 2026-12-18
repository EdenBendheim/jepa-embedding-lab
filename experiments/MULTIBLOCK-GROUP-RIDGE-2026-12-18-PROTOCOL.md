# Separate ridge penalties for low-level and frozen encoder features

The December 16 comparison found that concatenating encoder features
reduced accuracy relative to the color, texture, and within-patch edge
baseline. This comparison checks whether a stronger penalty on encoder
coefficients changes that result under the same ridge objective.

Use the same 500 fitting images, five folds, two trained encoder arms,
three matching random encoders, and patch shuffles 3002, 3003, and 3004.
Keep the original fold means and population standard deviations for
each feature, with the existing constant-column convention. Fit only on
original views. Keep the penalty on standardized low-level coefficients
at 0.1 and multiply the penalty on standardized encoder coefficients by
1, 4, 16, and 64. Leave the intercept unpenalized. Keep the archived
low-level head as the reference at every multiplier.

For each multiplier and view, report paired recovery and regression
counts relative to the shared low-level baseline and relative to each
trained encoder's same-initialization random encoder. Require multiplier
1 to reproduce December 16 on original and shuffled views. Report all
four multipliers without selecting one. The fixed fitting folds are for
diagnosis. This experiment draws only on existing local feature caches,
so it opens no new validation or test rows.
