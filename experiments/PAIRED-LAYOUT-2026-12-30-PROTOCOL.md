# Fixed synthetic comparison of visible layout with matched brightness

The December 28 predictor was sensitive to the donor image and nearly
insensitive to rearranging visible patches. This task makes arrangement
predictive. Each 4×4 image has two stripe values assigned to four rows,
with all columns of a row repeating its patch. The two members of a
pair flip which rows get each value. Both have two rows of each value,
including the same four-component patch vectors, mean intensity, and
distribution of patch values. The left two columns form the visible
context. The right two columns form the target.

## Locked comparison

- Use the compact 4×4 model from December 28 and seeds 29, 31, and 37.
  Train each model for 96 updates, with four pairs per batch. Generate
  training pairs from seed 50,000 plus the model seed. Use AdamW at
  0.001, gradient clipping at 1, Smooth L1, and target EMA at 0.99.
- Generate separate panels of 128 calibration pairs and 48 scoring
  pairs with seeds 3,030,029 and 1,030,029. All models use the same
  panels. Neither scoring nor calibration enters JEPA training.
- Use each seed’s frozen initial teacher on the original scoring
  images for all losses. Score the initial and trained outputs under
  aligned context and under a swap of only the two pair members’
  visible patches. Retain the original scoring targets. Both contexts
  are drawn from the generator and have the exact same visible
  multiset for a given anchor.
- Fit the previous brightness-plus-position ridge control to masked
  targets on the calibration panel alone. Compute the mean in a
  common visible value order so floating-point summation cannot
  distinguish layouts within a pair.
- Compute the mean prediction loss when each pair must share its
  prediction at each target coordinate. The coordinate-wise midpoint
  of the two teacher vectors minimizes this shared loss by symmetry
  and convexity of Smooth L1. This minimum uses scoring labels.
  Report it as a reference bound for order-invariant predictors.

The primary contrast is the matched half-swap loss minus aligned loss
at step 96. Average member losses within each pair before computing
paired wins, losses, or ties. Also report the initial contrast, the
brightness control and the shared-prediction bound. Report every
seed and contrast regardless of direction. This task deliberately
uses a fixed mask and an easy continuation rule. It tests spatial
conditioning with matched patch values and leaves real-image
transfer, varying masks, and CIFAR-10 evaluation open.
