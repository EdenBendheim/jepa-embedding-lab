# Calibrated row correction for frozen synthetic predictions

The December 30 stripe benchmark held the entire visible patch multiset
fixed and found a small layout effect. This experiment tests a coordinate
prior that can follow the generator’s row structure. Its only new feature
is the mean intensity of the visible patches in each target patch’s row,
centered by the full visible mean of the image.

- Reproduce the December 30 predictor recipe for seeds 29, 31, and 37,
  with 96 updates each. Freeze the trained predictors and continue to
  score against each seed’s common frozen initial teacher.
- Generate 128 calibration pairs with seed 3,101,029 and 48 scoring pairs
  with seed 1,101,029. Use the same independently generated panels for
  every comparison. Keep both members of each pair together.
- Fit only on left- and right-half masks. Fit the existing brightness
  and position readout on the masked teacher targets from both masks.
  For each of the brightness and frozen JEPA predictions, fit one
  slope per target position and teacher channel on half the difference
  between the two members’ residuals. Use the corresponding half
  difference of their row features and ridge penalty 0.01. The
  correction adds the fitted slope times the centered row feature
  to each individual prediction. It never sees the scoring target.
- Score the left-half mask and a held-out checkerboard context with
  two visible patches in every row. Keep the context indices fixed
  within a pair. Score each corrected predictor with aligned context
  and with the other pair member’s visible values. Keep original
  teacher targets in both cases. The uncorrected predictors and the
  shared-prediction lower bound are reference rows.

The primary contrast is the frozen JEPA’s mean Smooth L1 minus its
corrected mean Smooth L1 on the checkerboard mask. Also report the
brightness-plus-row control, both matching-mask scores, and per-seed
pair wins, losses, and ties. The scoring units are complementary
pairs. The bound constrains predictors that assign both members of
each pair the same output, and uses the scoring labels. This is
a calibrated readout test on generated stripes with known row
structure. CIFAR-10 and other continuation rules stay outside it.
