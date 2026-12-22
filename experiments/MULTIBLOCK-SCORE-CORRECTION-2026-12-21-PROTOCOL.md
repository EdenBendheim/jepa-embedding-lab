# Encoder corrections to a frozen low-level classifier

Keep the December 16 color, texture, and within-patch edge heads fixed.
For each of five folds on the existing 500 fitting images, compute the
residual between one-hot labels and the low-level scores on that fold's
fitting rows. Fit an encoder-only ridge correction to these residuals
with penalties 0.1 and 6.4. Normalize only on those rows and leave the
correction intercept unpenalized. Add the correction to the low-level
scores and classify by the largest corrected score.

Use both trained encoders and their same-initialization random controls
for all three seeds. Apply each head to the same original and three
shuffled held folds without refitting. Report all penalties, paired
recoveries and regressions against the unchanged low-level head, and
matched trained-versus-random comparisons. Keep individual fold state
fingerprints in the local report and check them on reproduction.

The fitting folds measure the behavior of this diagnostic. Neither
penalty is selected, and no independent validation or test rows enter
the comparison.
