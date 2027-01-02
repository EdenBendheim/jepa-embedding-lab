# Experiment plan

Started September 29, 2026; model implementation completed its first working synthetic training/checkpoint milestone October 2. CIFAR-10 RGB images and frozen-embedding classification were selected October 3 as the first public-data experiment. Geospatial experiments remain a later direction.

## Foundation

- [x] Synthetic single-channel image patchification with shape and finite-value checks.
- [x] Seeded target-block/context masking; target/context separation and index tests.
- [x] CLI inspection of patch and mask contracts.
- [x] Select CIFAR-10 and frozen-embedding ten-class classification as the first public experiment.
- [x] Write fixed train/validation/test manifests while preserving the official test partition.
- [x] Add RGB input adaptation with tested channel/patch order and a fixed transform.
- [x] Run a bounded public-data training smoke check using training images only.
- [x] Extend resumable training/checkpoints to public data, preserving manifest identity and sample RNG state.
- [x] Run a bounded public-data pilot and resume it while preserving training state.

## Compact model — begin October 1

- [x] Add PyTorch context encoder, stop-gradient target encoder, and predictor.
- [x] Implement EMA updates and checkpoint/config persistence.
- [x] Verify gradient boundaries, mask gather shapes, and EMA behavior.
- [x] Run a small smoke experiment; log embedding variance and training loss.
- [x] Establish a frozen pretrained baseline appropriate to the selected modality.

## Custom embeddings and useful comparisons

- [x] Extract frozen full-image context/target embeddings with a documented pooling rule.
- [x] Add seeded random-encoder and raw-pixel feature representations on identical fixed examples.
- [x] Verify feature artifacts against selected examples/labels, numerical integrity, architecture, and weight/runtime provenance before evaluation.
- [x] Add a shared class-balanced pilot manifest and exact-subset feature extraction without test selection.
- [x] Persist features/labels with exact partition indices, manifest/checkpoint identity, and configuration.
- [x] Compare three embedding widths at the same update/data/evaluation budget.
- [x] Compare learned versus fixed spatial positions at width 32 under matched initialization, budgets and fresh rows.
- [x] Replay and retain observed selections in a source-file-pinned flat exposure ledger.
- [x] Add resume-bound positional amplitude and matched scale-comparison APIs.
- [x] Predeclare a fixed-position amplitude contrast with retained exposure history.
- [x] Train and evaluate that contrast with matched journals and frozen fresh-row scoring.
- [x] Hold the data split, downstream task, update budget, and evaluation code fixed.
- [x] Add frozen cosine-neighbor selection, saved indices and untuned confirmation.
- [x] Persist selected probe weights/normalization with source identity and reproduced scores.
- [x] Add a matched regularized ridge head and a larger predeclared pilot.
- [x] Fit bounded linear probes with training-only normalization and validation-only hyperparameter selection.
- [x] Run a matched real-image checkpoint/random/pixel comparison and report its exploratory pilot limitations.
- [x] Repeat classifier initialization on matched frozen features and label the limited uncertainty scope.
- [x] Repeat encoder-training/random-encoder seeds in a bounded pilot and distinguish descriptive seed variation from test/data uncertainty.
- [x] Compare fixed-checkpoint mean/max/mean_std with matching random pooling and shared pixel classifiers.
- [x] Inspect verified feature geometry and reproduce selected classifiers/paired class errors.
- [x] Implement resume-bound custom masks and run a declared 4x4-target pilot matched to actual historical image order.
- [x] Reserve balanced confirmation rows excluding all declared earlier tuning examples.
- [x] Score frozen selected AdamW/ridge classifiers on fresh examples without refitting or retuning.
- [x] Publish configurations, provenance, plots, a results table, and a small row-and-label embedding explorer.
- [x] Train and resume multi-block CIFAR-10 checkpoints with replayed image order and frozen encoder provenance.
- [x] Run a predeclared one-block versus four-block pilot on fixed fitting rows with matching random and RGB controls.
- [x] Compare joint and separate prediction across three seeds with identical masks, initialization and image order.
- [x] Time joint and separate training in both run orders and estimate a longer training budget.
- [x] Run longer matched trajectories and a frozen comparison on unused validation rows.
- [x] Diagnose color association and patch layout sensitivity on the original fitting panel.
- [x] Compare position-sensitive quadrant readouts with matched random and regional RGB controls.
- [x] Pilot a target-block margin against prediction-only training with matched quadrant and RGB controls.
- [x] Separate matching-image gaps from teacher coordinate sensitivity on fixed fitting rows.
- [x] Compare frozen target matching against near, random and far donors in average RGB.
- [x] Audit regional color donor balance and within-quadrant layout on the same fitting rows.
- [x] Match regional donor pairs on common whole-image RGB support and score flat-color controls.
- [x] Change predictor and teacher color inputs separately on the same donor pairs.
- [x] Measure color-only frozen quadrant readouts with original and same-view heads.

- [x] Compare a nonlinear regional RGB kernel with matched trained and random residual heads.

- [x] Separate RGB projection and class head effects with a crossed frozen readout.

- [x] Compare frozen features with color and edge controls on a regional shuffle.
- [x] Replay the full edge comparison from saved folds without image access or refitting.

- [x] Verify the RGB-plus-edge gain with frozen heads on a new balanced validation reservation.

- [x] Split edges within and across patches and test transfer on multiple fixed shuffles.

- [x] Compare matched frozen encoder additions to RGB and within-patch edges across the same shuffles.

- [x] Add and ablate invariant patch color and texture distributions, then measure matched encoder gains over the combined control.

- [x] Hold the low-level ridge penalty fixed while varying the encoder penalty on cached fitting folds.

- [x] Isolate the saved joint head's low-level contribution and compare encoder-only corrections to frozen low-level scores.
- [x] Show masked predictor inputs, exact checkpoint resume, and a fixed-teacher comparison in synthetic demonstrations.
- [x] Compare synthetic gains against position-only and affine controls, and measure sensitivity to swapping visible context under fixed masks.
- [x] Track matching, rotated and donor context over one resumable synthetic trajectory and compare a brightness-only readout on fresh generated scoring images.
- [x] Test a synthetic continuation rule with exactly matched visible patch vectors and compare against a shared-prediction loss bound.
- [x] Test a calibrated row correction on the frozen predictor and a brightness control, with a checkerboard mask held out of fitting.

## Next session

The October 30 run continued into October 31 with the objective-specific
feature/tuning/confirmation workflow. Shared controls, complete candidate-state
replay, selected-state locks and pre-access observation receipts work in
synthetic integration tests, including interrupted recovery and no-fit/no-image
replay. The [complete prospective protocol](experiments/CONTEXT-VARIANCE-2026-10-31-PROTOCOL.md)
retains the earlier 500-row unscored reservation and original history. All six matched
budgets now completed 2,223 updates each with equal actual image order. Locked frozen
confirmation is now complete: regularized/prediction-only AdamW 22.13%/29.20%,
primary −7.07 points. Ridge and kNN also worsen; all 280 candidate states, 40
selected heads and 10 indices replay without refitting or raw-image reads.
The [November 3 fitting-image audit](experiments/OBJECTIVE-REPRESENTATIONS-2026-11-03.md)
separates image, mask, and interaction effects and tests prediction alignment.
The variance penalty increases between-image spread about 10.6 times while
effective rank falls from 3.53 to 1.88. The own-image prediction advantage
persists across all tested trained masks. The [November 4 RGB audit](experiments/COLOR-RECONSTRUCTION-2026-11-04.md)
now reconstructs cached representations on five disjoint scoring folds within
the original fitting selection. Aligned R² is .822 prediction-only, .604 penalty,
and .934 random; permuted controls are negative. The penalty's residual rank
remains 2.22, so a simple linear-color explanation is incomplete. The
[November 7 spatial comparison](experiments/SPATIAL-POOLING-2026-11-07.md)
is now complete: trained quadrants 25.40%, matching random 25.27%, repeated
global mean 25.67% on fixed classifier folds within the fitting selection.
All 130 saved heads reproduce the report without refitting or image access.
This does not justify spending fresh rows on pooling-only confirmation.
The [November 8 multi-block foundation](experiments/MULTIBLOCK-2026-11-08.md)
adds disjoint tiled targets, shared context/teacher passes, independent
predictor passes, gradient isolation and exact synthetic resume. The
[November 11 pilot](experiments/MULTIBLOCK-CIFAR-2026-11-11.md) extends it to
fixed CIFAR training rows, verified checkpoint loading and exact real-data
resume. The matched 32-update runs produced 22.0% for four 2×2 blocks and
22.8% for one 4×4 block versus 24.4% for matching random features on shared
ridge folds. One of 500 scoring rows overlaps encoder training. Predictor
sequence work differs. The [November 12 grouping comparison](experiments/MULTIBLOCK-GROUPING-2026-11-12.md)
fixes all masks while comparing one joint pass with four separate passes.
Joint averages 23.47% versus 23.80% separate and 24.40% random over three
seeds. It reduces predictor tokens from 160 to 52 per image. The
[November 14 CPU timing](experiments/MULTIBLOCK-TIMING-2026-11-14.md) measures
a 30.4% median reduction in step time across six pairs. The ten-second projection
fits 941 separate and 1,000 joint updates, with the joint arm capped by the
trainer. The [November 18 longer comparison](experiments/MULTIBLOCK-BUDGET-2026-11-18.md)
uses the uncapped seven-second projection, saving separate and joint at 658
updates and joint again at 960. On 300 fresh rows, the longer arm averages
27.11% versus 25.22% separate and 27.33% RGB statistics. Equal-update joint
averages 25.00%. The longer run uses 3–4% more loop time and 10–20% more
trainer wall time. The same frozen heads and scores replay.
The November 18 bundle at `runs/multiblock-budget-20261118/observed-exposure.json`
retains 3,546 observed rows and 1,454 unused at that stage. Preserve earlier source
files. Keep the result frozen and the official test reserved. The
[November 19 fitting-panel audit](experiments/MULTIBLOCK-AUDIT-2026-11-19.md)
finds RGB reconstruction R² of .782 for joint at 960 updates. RGB plus its
residual features scores 24.73%, close to the 24.60% matching random control.
Patch shuffling barely changes the mean-pooled scores. These findings leave
the validation difference unexplained. The
[November 20 spatial readout audit](experiments/MULTIBLOCK-SPATIAL-2026-11-20.md)
finds that joint quadrant features improve fixed-fold accuracy from 23.60% to
25.13%, close to matching random at 25.20%. Regional RGB leads at 27.20%.
Shuffling either patches or feature-cell order lowers quadrant scores.
This fitting-panel result does not warrant another validation reservation
for pooling alone. A future position-aware training contrast can retain
regional RGB and random controls.

The [November 25 target-block margin pilot](experiments/MULTIBLOCK-POSITION-2026-11-25.md)
holds joint predictor geometry, initialization, masks and image order fixed.
It scores 25.60% on the original quadrant fitting folds versus 25.40% for
prediction only, 25.20% for random and 27.20% for regional RGB. The gain
amounts to three net recoveries across the repeated panel. Keep held-out
rows reserved. A future objective needs to show a stronger fitting-panel
advantage over regional RGB or isolate what the encoder learns beyond
absolute position before spending a fresh reservation.

The [November 26 frozen teacher audit](experiments/MULTIBLOCK-TEACHER-2026-11-26.md)
finds that the two trained predictors retain a large own-image advantage even
when each image retains only its mean RGB. The position margin increases
the patch-preserving coordinate gap from 0.000048 to 0.000061 Smooth L1.
This is a small effect on the same fitting panel. An informative next
diagnostic would match donor images by color before measuring any remaining
own-image gap. Keep validation and test reserved.

The [November 28 color-matched donor audit](experiments/MULTIBLOCK-COLOR-2026-11-28.md)
finds that color-near donors shrink the original matching gap by about 94%
for both trained arms. Similar gaps across those arms leave an advantage
from the added margin open. The remaining matching difference can include
contrast, region-specific color or other image structure. A future audit
can match regional RGB as well and keep the same fitting rows.

The [November 30 regional audit](experiments/MULTIBLOCK-REGIONAL-2026-11-30.md)
reproduces the global condition and shows that quadrant matching roughly
doubles whole-image color distance. The two trained models show similar small
changes after shuffling patches within quadrants. An audit with the same
whole-image color tolerance for each donor set would test the remaining
regional difference on common support. Validation and test remain reserved.

The [December 1 paired audit](experiments/MULTIBLOCK-CALIPER-2026-12-01.md)
keeps donor distances in the same global RGB bins and finds similar
regional sensitivity in both trained arms on 415 fitting anchors. The
far-minus-near gap persists after within-quadrant shuffling and shrinks
when the images are reduced to mean RGB. A next fitting-only diagnostic
could compare individual channel offsets more tightly or perturb the
teacher and predictor inputs separately. Downstream benefit remains an
independent evaluation question.

The [December 2 crossed audit](experiments/MULTIBLOCK-CROSSED-2026-12-02.md)
shows that original teacher targets sustain the regional donor gap even
with a flat predictor input. Flattening teacher inputs shrinks the gap
with either predictor view. Further changes to the training recipe should
be judged by frozen encoder readouts against the regional RGB and
same-initialization controls. Keep held-out rows reserved until a new
comparison is declared.

The [December 6 color readout](experiments/MULTIBLOCK-READOUT-2026-12-06.md)
uses the same 500 rows and five folds as November 25. Both trained arms
lose readable class signal on color-only views. Refitting the head on
each view recovers some accuracy. On whole-image mean RGB, the trained
arms score near the matching random encoders. The frozen fitting-panel
results leave downstream benefit and a position-margin advantage open.

The [December 7 regional RGB residual audit](experiments/MULTIBLOCK-RESIDUAL-2026-12-07.md)
uses the December 6 frozen cache. On original images, adding the
trained residuals beats adding the matched random residuals. The
combined readouts trail quadratic RGB alone on average for each view.
The quadrant-mean view also favors trained residuals despite retaining
only color. Keep validation and test reserved for a declared comparison
with a stronger fitting-panel result. Carry forward both regional RGB
and matched random encoders.

The [December 9 regional RGB kernel comparison](experiments/MULTIBLOCK-KERNEL-2026-12-09.md)
keeps the frozen views and fitting folds fixed. The trained advantage
over random shrinks below half a percentage point on original images,
and linear regional RGB still has the highest accuracy there. The
embedding projection and class head both changed. Carry forward the
linear RGB control and keep validation and test data reserved.

The [December 10 crossed readout](experiments/MULTIBLOCK-CROSSED-READOUT-2026-12-10.md)
reproduces both earlier configurations and separates their changes.
On original fitting images, switching the head shrinks the matched
trained advantage at either projection. Switching the projection at
either head increases the gap. Keep strong RGB and same-seed random
controls in future comparisons. Held-out performance remains open.

The [December 11 edge comparison](experiments/MULTIBLOCK-EDGES-2026-12-11.md)
finds that RGB plus edges improves on RGB alone on the original
fitting folds. The two trained additions beat their matched random
additions, and the simplest RGB-plus-edges head still leads on average.
Carry this control into future frozen-readout studies and keep
the official test set reserved.

The [December 12 validation comparison](experiments/MULTIBLOCK-EDGE-CONFIRMATION-2026-12-12.md)
reproduces the edge advantage on 200 newly reserved rows. RGB plus
edges scores 42.50%, versus 36.50% for regional RGB. No trained
addition improves on RGB plus edges. Use the latest local bundle at
`runs/multiblock-edge-confirmation-20261212/observed-exposure.json`
for future reservations. It records 3,746 observed rows and 1,254
remaining relative to the declared history. Preserve all pinned
predecessors and keep the official test split reserved. Treat the
December 12 validation results as frozen.

The [December 13 patch edge comparison](experiments/MULTIBLOCK-PATCH-EDGES-2026-12-13.md)
shows that the within-patch edge control preserves every prediction
when the patches move, while the boundary-crossing control loses
accuracy under the original head. The pooled control still scores
highest on original fitting images. Carry both controls into tests
of frozen feature dependence on layout. The most recent validation
bundle remains the December 12 bundle.

The [December 15 frozen encoder transfer comparison](experiments/MULTIBLOCK-PATCH-TRANSFER-2026-12-15.md)
adds the three matched encoder arms to invariant RGB and within-patch
edges. The trained additions average about 31.2% on the original
fitting folds and about 31% under the original-head shuffle. Pooled
edges alone still lead the original images. The measured additions
leave open whether finer within-patch statistics account for their
gains. Keep both low-level controls for follow-up and reserve held-out
examples for a declared experiment.

The [December 16 patch distributions comparison](experiments/MULTIBLOCK-PATCH-DISTRIBUTIONS-2026-12-16.md)
raises the within-patch control to 31.40% using simple distributions
over intact patches. Adding either trained encoder reduces accuracy
under the fixed ridge recipe. Keep the combined and pooled-edge
controls in subsequent fitting studies. Independent accuracy and the
source of the remaining trained-versus-random difference remain open.

The [December 18 encoder regularization comparison](experiments/MULTIBLOCK-GROUP-RIDGE-2026-12-18.md)
reproduces the equal-penalty result and finds that stronger encoder
penalties narrow the loss relative to the low-level control. At 64×,
the trained and matched random additions all average about 30.8% or
less, compared with 31.40% for the control. Keep validation reserved
for a declared comparison with a stronger fitting-panel result.

The [December 21 correction comparison](experiments/MULTIBLOCK-SCORE-CORRECTION-2026-12-21.md)
shows that the saved joint head uses encoder information while its
low-level component scores below the separately fitted control.
Freezing the low-level head and learning a separate correction still
scores below that control on the fitting folds. Keep the original
control and the validation boundary in further experiments.

The [December 22 synthetic comparison](experiments/SYNTHETIC-CONTEXT-CONTROLS-2026-12-22.md)
shows that the short training run reduces frozen-teacher loss and
benefits from matching visible context. The calibrated position-only
and affine controls still have lower loss. Future improvement can
measure gains against these controls before returning to CIFAR-10
evaluation.

The [December 28 synthetic layout comparison](experiments/SYNTHETIC-LAYOUT-2026-12-28.md)
shows a growing donor gap across the training trajectory and a near-zero
within-image rotation gap. The scalar brightness control still leads
the trained predictor. The [December 30 paired-layout comparison](experiments/PAIRED-LAYOUT-2026-12-30.md)
gives the predictor different targets for the same visible patch multiset.
After 96 updates the aligned loss is 0.27750 versus 0.28024 after a
layout swap. Brightness and target position still score lower at
0.26714. The [January 1 row-readout comparison](experiments/ROW-READOUT-2027-01-01.md)
tests a task-specific coordinate prior on fresh pairs. The calibrated
row correction transfers to a checkerboard mask, and the equivalent
brightness correction scores lower still. Learned spatial transfer
across continuation rules remains open. Keep CIFAR-10 validation and
test rows reserved.

The [October 18 position comparison](experiments/POSITION-2026-10-18.md) is
complete: three new fixed-position runs and three historical learned-position
runs, 2,223 updates each with matched non-position initialization and actual
image order. On 500 fresh rows, trained fixed AdamW 29.04% versus learned-position
27.47%, but fixed random 28.93%. A general trained-feature advantage remains
unproven; pixel kNN is still higher. Reproduced 60 linear artifacts and 13 indices,
plus paired fresh recoveries/regressions, with no-refit cache replay.

The [October 19 exposure audit](experiments/EXPOSURE-2026-10-19.md) resolves
the historical depth blocker. Six pinned source files retain all 2,246 declared
observed rows, with 2,754 remaining. Source replay, append-only evidence extension,
version-three selection, validation-only features and no-refit scoring work. The
500-row reservation smoke is unscored; a future experiment must predeclare its
contrast and use complete then-current history. Fingerprints cannot detect
omitted experiments, so keep original files and register all new observations.

The [October 20 amplitude protocol](experiments/SCALE-2026-10-20-PROTOCOL.md)
was executed [October 22](experiments/SCALE-2026-10-22.md): three new .02 runs
versus pinned 1.0 controls, equal capacity and exact actual image order. Fresh
AdamW means are 25.53% / 26.51%, a negative −0.98-point primary contrast.
Random controls remain close; useful learned embeddings are not established.
The driver locks and audits all states, records conservative exposure before
fresh access, and supports no-fit/no-image cache replay.

The [October 24 training-only audit](experiments/STABILITY-2026-10-24.md)
compares original fitting-image context/teacher geometry and matching random
controls. Context effective rank is 3.25–3.88 and endpoint teacher CKA exceeds
0.993, without proving quality or temporal stability. No held-out rows were read.
The [October 25 fixed-mask audit](experiments/MASKED-CONTEXT-2026-10-25.md)
completed the full/subset/masked comparison on these same training rows. Low
effective rank persists; four-mask sensitivity cannot establish useful features
or robustness. October 27 added an opt-in variance hinge on visible-context
image means, with synthetic/CIFAR training, exact resume/budget identity and
validated frozen-feature provenance. Prediction-only defaults remain unchanged.
The [prospective objective recipe](experiments/CONTEXT-VARIANCE-2026-10-27.md)
specifies the contrast; the matched training driver and source pins now exist.
Its downstream scoring path is complete; the intervention worsened fresh
accuracy. No quality gain is established.
Do not tune on the latest confirmation scores.
For historical replay, retain `runs/context-variance-20261031/observed-exposure.json`
and its predecessor `runs/scale-20261020/observed-exposure.json` plus all original
source files. That historical bundle retains 3,246 observed rows with 1,754 unused; the
500-row objective reservation is now observed. Fingerprints cannot detect omitted
experiments; retain all original evidence. Keep the official test reserved.
No raw images, features, weights or row-level evidence belong in public commits.
