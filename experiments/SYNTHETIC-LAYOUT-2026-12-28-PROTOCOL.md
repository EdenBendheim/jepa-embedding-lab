# Visible layout across a synthetic training trajectory

The December 22 donor swap changed both spatial arrangement and overall
brightness. This comparison rotates visible patch vectors within the same
image, preserving their complete multiset. The fixed masks and initial
teacher targets make the loss comparison paired by scoring image.

## Locked setup

- Use the same 4×4 width-16, depth-1 encoder configuration and seeds 29,
  31, and 37. Use the default synthetic trainer and record steps 0, 12,
  48, and 96 from a single resumed trajectory per seed.
- Generate 48 fresh scoring images with seed 1,028,029 and 128 separate
  calibration images with seed 3,028,029. Use the default mask geometry
  with consecutive mask seeds starting at 2,028,029 and 4,028,029,
  respectively. Each model seed receives the same panels and masks.
- Freeze each seed's initial teacher for every checkpoint and compute the
  reference targets from the original scoring images. The target and
  unused patch values remain unchanged in both predictor interventions.
- Score the matching context and average across three interventions of
  each kind. Rotate the same image's visible patch list by 1, 4, and 7
  offsets while keeping coordinates fixed. For the separate donor control,
  rotate images by 1, 13, or 25 rows and insert only the donor values at the
  anchor's visible coordinates.
- Keep the position-only Smooth L1 control fitted on full teacher vectors
  from the calibration images. Fit a separate brightness-only readout to
  masked calibration targets with an intercept and one slope per coordinate
  and channel. Use the scalar mean of the visible values and a fixed
  0.01 penalty on the slope in the squared-error fit. Also score
  the existing per-image affine reconstruction using the initial teacher.
  That control uses the synthetic generator's structure and teacher weights.

Report paired mean Smooth L1 loss changes and per-image wins, losses, and
ties. The primary contrast is rotated minus matching context loss at step
96. Keep all stages and controls visible even if that contrast is zero or
negative. Compare changes against the stage-0 difference and compare matching
loss with each baseline. Seed summaries are descriptive because the scoring
images are shared. Patch rotations can produce patterns outside the generated
image distribution. These comparisons describe visible-input sensitivity on a
toy task and leave CIFAR-10 fitting, validation, and test rows untouched.
