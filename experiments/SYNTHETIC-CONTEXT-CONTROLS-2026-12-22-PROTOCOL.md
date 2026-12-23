# Context controls for synthetic masked prediction

Use the compact 4×4 model from the frozen-teacher demo. Train the
predictor for 12 CPU steps at each seed 29, 31, and 37. Score both the
initial and trained predictor against the corresponding initial teacher
on the same 32 generated images and masks. Use a separate 64-image
calibration panel for the position-only baseline. The data seeds are
1,000,029 for scoring and 3,000,029 for calibration, and the scoring mask
seeds start at 2,000,029.

Compare the trained prediction with three controls.

- Fit one vector per patch position to the initial teacher on the
  calibration panel by minimizing the same Smooth L1 objective.
- Rotate scoring images by 1, 9, or 17 positions to replace only the
  visible contents at each anchor's mask coordinates. Keep the anchor
  teacher and mask fixed. Score both initial and trained predictors on
  every rotation and report their means across the three rotations.
- Fit an affine intensity surface from each scoring image's visible
  patch means, reconstruct the full grid, and encode it with the
  initial teacher. This control explicitly uses the data generator's
  spatial structure and has access to the frozen teacher weights.

Report separate Smooth L1 means and paired wins, losses, and ties.
A positive reduction is a lower loss for the candidate. Compare all
prespecified seeds and document the shared scoring panel. This study
measures generated spatial patterns. It uses no CIFAR-10 images.
