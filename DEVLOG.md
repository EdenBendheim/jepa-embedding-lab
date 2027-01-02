# Development log

## January 1, 2027

- Fitted visible-row slopes to paired residuals from frozen JEPA and
  brightness baselines. Calibration used complementary half masks.
  Scoring used fresh generated pairs with a half mask and a checkerboard
  mask excluded from calibration.
- On the checkerboard, the correction reduced frozen JEPA loss from
  0.29419 to 0.06765 and improved all 48 pairs at each seed. The
  corrected brightness baseline reached 0.04916. The row continuation
  prior is specific to the generated task. Real-image transfer remains open.
- The new aggregate report reproduced byte for byte. Prior synthetic
  reports replayed, and the December 12 CIFAR-10 replay verified 21
  classifiers with zero refits or encoder calls.
  [Protocol, results, and reproduction](experiments/ROW-READOUT-2027-01-01.md)

## December 30, 2026

- Locked a generated stripe task with identical visible patch vectors
  and fixed mask coordinates across each pair. Train and score use
  different seeds. Unit tests verify exact regeneration and paired
  brightness equality.
- After 96 updates, changing the layout increased mean loss from
  0.27750 to 0.28024. The brightness-plus-position baseline scored
  0.26714. The shared-prediction minimum was 0.24889. The frozen
  initial teacher distinguished both members of all 48 pairs at
  every seed.
- The new report and both earlier synthetic comparisons reproduced
  byte for byte. The prior CIFAR-10 frozen replay verified 21
  classifiers. Current results measure one fixed synthetic mask.
  Real-image quality and transfer to other masks remain open.
  [Protocol, results, and reproduction](experiments/PAIRED-LAYOUT-2026-12-30.md)

## December 28, 2026

- Added same-image visible patch rotations and a scalar brightness
  control. Fixed 48 generated scoring images and 128 calibration images.
  Used one resumed trajectory through 12, 48, and 96 steps per model
  seed and scored all checkpoints against the initial teacher.
- At step 96, matching and rotated losses were 0.266907 and 0.266931.
  Donor context loss was 0.395552. Brightness and target position scored
  0.229309. The rotation gap changed sign at one seed.
- The full synthetic report reproduced byte for byte. Verified all
  21 saved December 12 validation classifiers with zero refits or
  encoder calls. The layout effect is specific to these generated
  patterns and this intervention. CIFAR-10 evaluation remains reserved.
  [Protocol, results, and replay](experiments/SYNTHETIC-LAYOUT-2026-12-28.md)

## December 22, 2026

- Added a position-only Smooth L1 baseline fitted on a separate
  calibration panel, a visible-context donor swap, and an affine
  reconstruction baseline for the generated spatial patterns.
- At three seeds on 32 shared scoring images, training lowered
  frozen-teacher loss from 0.5265 to 0.3495. Swapped context raised
  trained loss to 0.3806. The position-only and affine controls scored
  0.3177 and 0.0014.
- The fixed-seed report reproduced byte for byte. The December 12
  validation replay verified 21 heads with zero fits or encoder calls.
  Generalization beyond the generated panel remains open.
  [Results and reproduction](experiments/SYNTHETIC-CONTEXT-CONTROLS-2026-12-22.md)

## December 21, 2026

- Replayed 45 saved joint classifiers with their encoder coefficients
  masked. The trained arms fell to about 26% on the original fitting
  folds. The frozen low-level classifier scored 31.40%.
- Fitted 90 encoder corrections to the frozen classifier's residuals.
  With the stronger penalty, trained corrections reached 30.67–30.73%
  and matched random features reached 30.87%. Reproduction verified
  the coefficient fingerprints and paired counts without image or
  encoder checkpoint access. Held-out performance remains open.
- Added an interactive synthetic mask walkthrough. Playwright verified
  keyboard controls and the 390-pixel layout. The hidden-patch change
  moved the teacher output by 1.171 and left the predictor at zero
  change for seed 29.
- Moved the walkthrough commands to `experiments` after a full-suite
  check exposed the package-wide source pins used by historical runs.
  The commands work from the repository root and the original package
  files retain their previous fingerprints.
- The six-step synthetic resume demo matched every saved field and
  the loss history. On eight separately generated examples the
  12-step predictor reduced Smooth L1 against the same teacher from
  0.5044 to 0.2972.
  [Results and reproduction](experiments/MULTIBLOCK-SCORE-CORRECTION-2026-12-21.md)

## December 18, 2026

- Added a separate ridge penalty for the standardized encoder
  coefficients. Synthetic checks compare both solver shapes with the
  penalized normal equations and confirm exact equal-penalty behavior.
- Refit four declared penalties on the existing 500 fitting images.
  The equal-penalty setting reproduced the original and shuffled
  results from December 16. At 64×, trained additions scored
  30.73–30.80%, versus 31.40% for the low-level control.
- A second run reproduced the full report from local frozen caches
  with unavailable dataset and checkpoint paths. Held-out performance
  remains open. [Results and reproduction](experiments/MULTIBLOCK-GROUP-RIDGE-2026-12-18.md)

## December 16, 2026

- Added regional distributions for patch color and edge strength.
  Verified the new feature tensors were identical across all three
  shuffles of the same 500 fitting rows.
- The combined distributions recovered 29 errors and regressed on
  22 original images, for 31.40% versus 30.00% on the within-patch
  baseline. The trained encoder additions averaged 29.60% and
  29.67%. The pooled-edge head led at 32.40% on the original images.
- Guarded replay verified 40 existing edge heads, 15 new low-level
  heads and 45 encoder-addition heads with image access, encoder calls
  and fitting disabled. The December 12 exposure record retained its
  checksum. [Results and replay](experiments/MULTIBLOCK-PATCH-DISTRIBUTIONS-2026-12-16.md)

## December 15, 2026

- Extended the December 13 comparison to three matched encoder seeds on
  the same 500 fitting images and patch permutations. Verified the
  edge features for the two newly encoded views against the retained
  December 13 tensors.
- RGB plus within-patch edges reached 30.00%. Adding the prediction-only
  or position-margin encoders raised original fitting-fold accuracy to
  31.20% and 31.27%. The original heads scored 30.93–31.40% after
  shuffling across the two trained arms. Pooled edges still led on
  original views at 32.40%.
- Replayed 40 existing control heads and 180 new ridge heads with
  dataset access, checkpoint loading, inference and fitting disabled.
  The December 12 validation exposure record retained its checksum.
  [Results and replay](experiments/MULTIBLOCK-PATCH-TRANSFER-2026-12-15.md)

## December 13, 2026

- Split edge statistics within and across 4×4 patches. Preserved
  regional RGB and within-patch features across three fixed
  within-quadrant shuffles on the same 500 fitting rows.
- RGB plus within-patch edges scored 30.00% before and after
  shuffling. The original RGB-plus-boundary head fell from 31.00%
  to 12.40–13.80%, then reached 25.80–26.80% with shuffled-view refits.
  RGB plus pooled edges led the original fitting comparison at 32.40%.
- Reproduced the December 11 paired scores at seed 3002. The guarded
  replay verified 100 heads with dataset reads, encoder calls, and
  fitting disabled. The December 12 validation bundle stayed frozen.
- Interview explanation. “I separated edges inside the patches from
  edges that cross their boundaries. When I moved the patches, the
  inside-edge predictions stayed identical. The boundary-edge
  classifier lost much of its accuracy with the original head.”
  [Results and replay](experiments/MULTIBLOCK-PATCH-EDGES-2026-12-13.md)

## December 12, 2026

- Locked 21 ridge heads fitted on 500 original fitting rows and
  registered 200 new balanced validation rows before indexing them.
  The previous exposure bundle and its pinned sources verified.
- RGB plus edges scored 42.50%, versus 36.50% for RGB. The paired
  primary comparison recovered 30 errors and regressed on 18 examples.
  No trained embedding addition improved the RGB-plus-edge head.
- A guarded run indexed exactly the reserved validation rows. Replay
  verified all heads and paired counts with data access, fitting,
  and encoder inference disabled. The exposure bundle leaves 1,254
  validation rows available. The official test split remains reserved.
- Interview explanation. “I froze the classifier on the fitting set
  before opening validation. Adding edges corrected 12 net errors
  in 200 images. The trained embeddings didn't improve that baseline.”
  [Validation results and replay](experiments/MULTIBLOCK-EDGE-CONFIRMATION-2026-12-12.md)

## December 11, 2026

- Added regional edge statistics and a within-quadrant patch shuffle.
  The original readouts reproduce December 6. The shuffle preserves
  regional RGB and patch interiors.
- RGB plus edges reached 32.40% on the original fitting folds.
  Adding trained embeddings averaged 32.13% and adding matched random
  embeddings averaged 31.00%. The RGB-plus-edges head scored 25.60%
  on the shuffle before refitting and 30.00% afterward.
- Replayed 210 heads with dataset reads, checkpoint reads, inference,
  and fitting disabled. The feature cache and report checksums matched.
  The 500 fitting images cannot establish held-out performance.
- Interview explanation. “I added a simple color-and-edge baseline
  to see whether the embeddings captured more than low-level cues.
  The simple head won on these folds, and I can replay the comparison
  from saved heads without loading the encoders.”
  [Results and replay](experiments/MULTIBLOCK-EDGES-2026-12-11.md)

## December 10, 2026

- Crossed two RGB projections with two classifiers on the same
  frozen features, five folds, and three views. Checked each trained
  result against its matching random encoder and the same RGB head.
- On original fitting images, changing the head reduced the matched
  gap by 2.40 to 3.20 points. Changing the projection while holding
  the head fixed increased the gap by 0.20 to 0.93 points.
- The original combinations reproduced both prior reports down to
  per-class paired counts. Synthetic tests cover both original
  combinations, useful residual signal, and matched-effect arithmetic.
  The frozen-cache report replayed byte for byte.
- Interview explanation. “I changed two things at once and the model's
  advantage shrank. I ran all four combinations on the same folds.
  The classifier accounted for the drop across both color projections.
  The experiment still measures fitting images.”
  [Results and replay](experiments/MULTIBLOCK-CROSSED-READOUT-2026-12-10.md)

## December 9, 2026

- Added a fold-fitted RBF kernel for regional RGB and an additive
  residual kernel for each frozen encoder. The comparison uses the
  previous 500 fitting rows, five folds, and three color views.
- On original images, the two trained combined heads average 26.60%
  and 26.80%, versus 26.33% for the matched random heads. Linear
  regional RGB reaches 27.20%.
- Synthetic tests cover fold isolation, zero kernels, matched controls,
  and changed-fold rejection. The cache run reproduced the prior
  linear RGB counts. Its report replayed byte for byte without dataset
  access, checkpoint access, or encoder inference.
- Interview explanation. “I used a nonlinear color control to check how
  sensitive the trained model's advantage was to the readout. The
  advantage over random shrank, and a linear color baseline still
  led on the fitting images.”
  [Results and replay](experiments/MULTIBLOCK-KERNEL-2026-12-09.md)

## December 7, 2026

- Fitted regional RGB projections inside the existing five classifier
  folds. Compared linear RGB, quadratic RGB, encoder residuals, and
  quadratic RGB with residuals across all three frozen views.
- On original images, the combined prediction-only and position-margin
  heads scored 24.73% and 24.87%. The combined random control reached
  22.20%. Quadratic RGB alone scored 26.20%.
- Checked the projection boundary, same-seed matching, and cache
  substitution with synthetic fixtures. Reproduced the prior RGB counts
  on all three views. The byte-identical report replayed without
  opening dataset files or checkpoints or running encoder inference.
- Interview explanation. “I asked whether a trained encoder added
  anything to a strong color baseline. It beat matched random features
  when I added the residuals, but the color-only classifier still won
  on these fitting folds.” [Results and replay](experiments/MULTIBLOCK-RESIDUAL-2026-12-07.md)

## December 6, 2026

- Extracted ordered quadrant readouts from the original, quadrant mean,
  and whole-image mean views of the same fitting rows. Reconstructed the
  original ridge heads and fitted separate heads to each altered view.
- The whole-image mean refits scored 19.80% for prediction only, 19.73%
  for position margin, and 20.13% for matching random encoders. The
  quadrant mean refits scored 23.60%, 23.07%, and 22.67% respectively.
  The regional RGB control reached 23.60% on quadrant means.
- Reproduced the original November 25 fold digest and correct counts.
  The first pass indexed 500 fitting images. Cache replay indexed zero
  images and reopened zero checkpoints. Both passed without encoder
  updates. The ridge heads refit from the feature cache on replay.
- Validation and test images remain reserved. Interview explanation.
  “I applied the original classifier to color-only features, then refit
  it on those features to see what class signal the encoder still
  exposed. A matched random encoder remained competitive.”
  [Results and replay](experiments/MULTIBLOCK-READOUT-2026-12-06.md)

## December 2, 2026

- Crossed the original and mean-RGB views of the frozen predictor and teacher.
  Each cell used the same 415 anchors, 2,075 pairs, four masks, and matched models.
- Kept the donor gap near 0.046 Smooth L1 with flat predictor inputs and
  original targets. Flat teacher targets lowered it to about 0.0013 with
  either predictor input. Both training objectives behaved similarly.
- Reproduced all 18 earlier same-view tensors exactly. Read 500 fitting
  images and zero validation or test images. Replay matched the aggregate
  without accessing images or running models. Synthetic tests checked the
  crossed pair order, per-anchor effects, and reference mismatch handling.
- Interview explanation. “When I removed image detail from the predictor
  alone, the loss still distinguished the regional donor groups. The gap
  shrank when I removed detail from the teacher. I would measure embedding
  quality separately.” [Results and replay](experiments/MULTIBLOCK-CROSSED-2026-12-02.md)

## December 1, 2026

- Declared five distinct regional near/far pairs within shared global RGB
  bins. The audit retained 415 of 500 fitting anchors and scored fixed
  coordinates on original, shuffled, and flat mean-RGB inputs.
- The trained far-minus-near gap was about 0.042 on original images
  and 0.0013 on flat inputs. The tighter radius, same-donor-class, and
  class-balanced checks showed similar original-image contrasts for
  both trained arms.
- Verified six frozen checkpoints, three matching random models, and
  exact fitting-image order. Replay reproduced the aggregate without
  opening images or checkpoints. Independent arithmetic verified all 27
  model/view contrasts and both pair filters.
- Interview explanation — “I matched whole-image color first, then asked
  whether trained predictions distinguished teachers whose regional color
  differed. The effect survived shuffling inside regions and nearly
  vanished when only average color remained.”
  [Results and replay](experiments/MULTIBLOCK-CALIPER-2026-12-01.md)

## November 30, 2026

- Matched donors by global RGB, quadrant RGB means, and quadrant RGB means
  plus standard deviations. Measured match quality under all three metrics
  and reused the same donors for original and within-quadrant shuffled images.
- Quadrant-moment matching lowered its own RMS distance from 0.1122 to
  0.0677 and raised global mean RMS from 0.0221 to 0.0469. The margin model’s
  matching gap rose from 0.01794 to 0.02768. Shuffling patches inside quadrants
  raised the gap another 0.00147.
- Focused regression tests, protocol preflight, aggregate arithmetic checks,
  and mask and training smokes passed. The audit read 500 fitting images,
  and replay reproduced the report with image access and inference disabled.
  Held-out classification remains open.
- Interview explanation — “I checked whether regional donor matching still
  kept overall color close. It improved the regional matches and loosened
  the global ones. Measuring both distances kept me from attributing the
  larger gap to spatial structure alone.”
  [Results and replay](experiments/MULTIBLOCK-REGIONAL-2026-11-30.md)

## November 28, 2026

- Selected near, random and far teacher donors from the entire fitting panel
  while preserving target slots. Reused the same donor groups across four
  masks, three seed pairs, and original and flat RGB views.
- The margin model’s original-image gap fell from 0.2810 with random donors
  to 0.0179 with color-near donors. The prediction-only arm’s near gap was
  0.0179, and the matched random control was −0.0012.
- Focused donor, loss, panel and cache tests passed, along with mask and
  synthetic training smokes. The real audit indexed 500 fitting images and
  the validated scalar cache reproduced the report with zero image reads
  or model calls. Validation and test stay reserved.
- Interview explanation — “I matched other images by average RGB and asked
  whether each frozen prediction still preferred its own teacher target.
  Matching color made the gap about 94% smaller for both training runs.”
  [Results and replay](experiments/MULTIBLOCK-COLOR-2026-11-28.md)

## November 26, 2026

- Reopened six verified position-pilot checkpoints and three seed-matched
  random models. Crossed image and block assignments under shared masks,
  held patch identity fixed while moving teacher coordinates, and repeated
  the image controls on mean-RGB and neutral views.
- The position-margin arm's own-image gap was 0.281 on original images
  and 0.390 with mean RGB only. Its coordinate gap was 0.000061, versus
  0.000048 for prediction only. These are descriptive fitting-panel errors.
- Focused control, mask, state-reopening and inference tests passed. Mask
  and synthetic training smokes passed. The pinned real-image audit replayed
  exactly with optimizer updates disabled, indexing 500 fitting and zero
  validation or test images each time.
- Interview explanation — “I gave the frozen predictor the same context
  and changed the teacher's image or positional labels. Matching the image
  mattered much more, and flat average color still supported a large matching
  gap.” [Results and replay](experiments/MULTIBLOCK-TEACHER-2026-11-26.md)

## November 25, 2026

- Added a same-image target-block margin to multi-block training. Prediction
  only remains the default. The CLI, exact resume and frozen encoder loader
  retain and validate the objective and per-step losses.
- Ran the predeclared three-seed CIFAR-10 fitting-panel comparison. Both
  arms used identical initialization, masks, image order and joint predictor
  geometry for 96 steps. Margin-trained quadrants scored 25.60% against
  25.40% prediction only, 25.20% random and 27.20% regional RGB.
- Focused objective, checkpoint, pair and spatial tests passed, as did
  protocol preflight, mask and synthetic training/resume smokes. The real
  pilot reproduced exactly from saved encoders with training disabled.
  The read audit confirmed zero validation or test images were indexed.
- The 500 fitting rows repeat across seeds, and one to four were sampled
  during encoder training for each seed. Regional RGB leads. Independent
  embedding improvement remains open.
- Interview explanation — “I changed the training objective while matching
  input order, masks and initialization. The position margin helped by 0.20
  points on fixed fitting folds, and regional color still did better.”
  [Results and replay](experiments/MULTIBLOCK-POSITION-2026-11-25.md)

## November 20, 2026

- Added global and ordered quadrant readouts with matched random and regional
  RGB features, fixed-fold ridge heads and two layout controls. The same
  head scores each original and perturbed view.
- The longer joint encoder improves from 23.60% to 25.13% with quadrant
  pooling. Matching random quadrants reach 25.20% and regional RGB reaches
  27.20%. Both shuffles reduce the longer joint quadrant score by more than
  two points. The results concern the original fitting images.
- All 44 focused tests, protocol preflight, mask and model smoke checks and
  aggregate checks passed. All prior global counts reproduce. Cache replay
  matches the report with image access and encoder calls disabled. Previous
  evidence and the validation exposure ledger retain their hashes.
- Interview explanation — “I compared two readouts of the same frozen tokens
  and used shuffled layout and color controls to see where the gains came
  from. Regional color features still scored highest.”
  [Results and replay](experiments/MULTIBLOCK-SPATIAL-2026-11-20.md)

## November 19, 2026

- Reopened 12 verified frozen sources from the November 18 study, including
  random initialization controls. Added color-preserving patch permutations,
  immutable feature caching, geometry, RGB reconstruction, fold-local residual
  classifiers and original-to-shuffled probe transfer.
- Global RGB statistics explain 78.2% of longer-joint feature variation.
  RGB plus learned residuals scores 24.73% on fixed fitting folds, versus
  24.60% with random residuals and 20.80% with RGB alone. A patch shuffle
  changes the longer-joint accuracy by −0.20 percentage points.
- The 39 focused tests, protocol preflight, model and mask smoke checks, and
  aggregate audits passed. Cache replay reproduced the exact report with
  no images indexed or encoder calls. Original scoring and exposure artifacts
  kept their hashes. The audit used only the prior 500 fitting images.
- Interview explanation — “I separated color association from layout sensitivity
  and kept the folding and random controls matched. The trained residuals added
  predictive signal, but the random baseline added almost as much.”
  [Results and replay](experiments/MULTIBLOCK-AUDIT-2026-11-19.md)

## November 18, 2026

- Added a measured budget schedule, bounded checkpoint chunks with timing
  receipts, and shared-prefix verification. Three seeds matched masks, image
  order and initialization through update 658. Joint continued to update 960.
- Locked ridge heads on 500 fitting rows, then registered 300 validation images
  outside the prior exposure ledger. Joint at 960 averaged 27.11%, separate at
  658 averaged 25.22%, and joint at 658 averaged 25.00%. Random, RGB statistics
  and pixels scored 25.44%, 27.33% and 20.33%. The extended joint loop took about
  3–4% more time than separate. Trainer wall time took 10–20% more.
- The 31 focused tests, protocol preflight, seeded mask demo, three-step smoke
  run and aggregate checks passed. Replay matched all scores with training and
  classifier fitting disabled. It indexed 300 registered validation images
  and zero training or test images. The exposure record retains 3,546 rows.
- Interview explanation — “I used a measured speed difference to plan a longer
  joint trajectory, kept the common prefix matched, and evaluated the frozen
  features against random, color and pixel baselines.”
  [Experiment and results](experiments/MULTIBLOCK-BUDGET-2026-11-18.md)

## November 14, 2026

- Added optional batch preparation, optimizer update and diagnostic timing.
  A timing-enabled resume reproduces the same weights, optimizer, RNG and
  journal as continuous untimed training.
- Timed both execution orders for three seeds in a predeclared CIFAR-10 run.
  Verified all 1,536 image reads use training rows and matched the earlier
  initialization, mask and image-order receipts. Joint used 69.6% of separate
  step time by the median paired ratio. A ten-second planning estimate gives
  941 equal updates or per-arm counts of 941 and a capped 1,000. The run
  measured the training loop on one CPU and spent no held-out rows.
  [Measurements and limits](experiments/MULTIBLOCK-TIMING-2026-11-14.md)
- Focused multi-block tests, protocol preflight, seeded mask and training demos,
  and aggregate and whitespace checks passed.
- Interview explanation — “I timed each grouping in both orders with identical
  masks and images. The joint pass cut CPU step time by 30%, giving me a
  measured basis for planning a longer comparison.”

## November 12, 2026

- Added joint target prediction to the forward pass, trainer, CLI and frozen
  loader. Joint output matches the model's ordered-union forward pass.
  Both modes exclude hidden pixels from predictions and stop teacher gradients.
  Resume preserves grouping and rejects changes to it.
- Predeclared three matched CIFAR-10 pairs with the same masks, initialization,
  image order and 32 updates per arm. On the same 500 training rows, joint
  averaged 23.47%, separate 23.80%, random 24.40%, and RGB statistics 20.80%.
  Joint uses 52 predictor tokens per image versus 160. These are short training
  runs scored on one fitting selection, with up to two rows overlapping
  encoder training. [Results and replay](experiments/MULTIBLOCK-GROUPING-2026-11-12.md)
- Reproduced all aggregates with encoder training disabled and verified the
  exact matched journals. Both passes indexed zero held-out images.
  The preceding 362 experiment artifacts retained their hashes. All 21
  focused tests, protocol preflight, mask and training smoke runs, and
  aggregate arithmetic checks passed.
- A real CIFAR joint run resumed after two updates and matched every field of
  a continuous four-update checkpoint. The November 11 layout report also
  reproduced with its recorded source revision and saved encoders.
- All 284 local tests passed on Python 3.12.14 and Torch 2.8.0 in 534.8 seconds.
- Interview explanation — “I isolated predictor grouping by matching masks,
  images and initialization. Joint prediction processed about two thirds
  fewer predictor tokens, with a small accuracy drop on the fixed folds.”

## November 11, 2026

- Added verified CIFAR-10 training reads and deterministic image-order replay.
  The multi-block API and CLI bind checkpoints to the manifest, mask schedule,
  actual sampled images, model, optimizer and random state. A real 2+2-update
  resume matched all fields of a continuous four-update checkpoint.
- Added frozen encoder loading with source, configuration, initialization and
  checkpoint checks. The paired driver validates existing arms before training
  a missing arm. The fixed classifier folds use the same training rows for both
  geometries, a matching random encoder and RGB statistics.
- Committed the bounded protocol before training. One 4×4 block and four 2×2
  blocks each used 32 updates and the same 128 images in the same order.
  Four blocks scored 22.0% versus 22.8% for one block, 24.4% for random and
  20.8% for RGB statistics. One scoring row overlaps encoder training.
  Four blocks process 160 predictor tokens per image versus 52. The result
  describes one seed and one fitting selection.
  [Pilot results and reproduction](experiments/MULTIBLOCK-CIFAR-2026-11-11.md)
- Recomputed the exact report from both saved encoders with encoder training
  disabled. Both passes indexed only the declared training rows. The prior
  objective study's 358 artifact hashes remained unchanged. Only aggregate
  scores and provenance hashes are published.
- All 282 local tests passed on Python 3.12.14 with Torch 2.8.0 (552.716 s).
  The seeded mask demo, historical trainer, four-block synthetic smoke,
  protocol preflight, aggregate arithmetic and whitespace checks passed.
- Interview explanation — “I matched initialization, image order and visible
  and target token counts, then compared frozen encoders with a random control
  on identical folds. The extra predictor passes came with lower accuracy in
  this small pilot.”

## November 8, 2026

- Added a bounded, seeded multi-target-tile sampler with complete partition
  checks. All targets are disjoint, and the shared context excludes the entire
  target union. Invalid overlap, nonrectangular blocks and unplaceable recipes
  fail explicitly; sampling preserves the caller's Python RNG.
- Added independent target-block prediction using one shared context encoding
  and one full-image stopped teacher pass. Tests reproduce separate block
  forwards exactly, count encoder/predictor passes, verify target stop-gradient,
  prove prediction invariance to hidden patches, and check zero hidden-patch
  gradients with nonzero context/predictor gradients.
- Added an opt-in synthetic trainer with atomic checkpoints, exact recipe/code/
  runtime identity, complete mask journal, model/optimizer/data/PyTorch RNG state,
  protected existing checkpoint destinations and finite per-block diagnostics.
  A 10+3-step CLI trajectory matches a continuous 13-step run in every checkpoint
  field and history row. A four-block, three-step smoke run also completes with
  finite losses. All 358 original experiment artifacts retained their hashes.
  [Implementation, bounds, commands and next comparison](experiments/MULTIBLOCK-2026-11-08.md)
- Eleven focused tests pass, including changed recipe/runtime/source/optimizer
  refusal, caller RNG preservation, exact whole-state resume, failed-save
  rollback and metrics/checkpoint path collisions. Historical model defaults
  and top-level pinned source files stay fixed. No real-data training, new
  held-out observations, paid compute or public weights/features were used.
- All 274 local tests passed on Python 3.12.14 (530.536 s). Historical seeded
  mask demo and three-step training, source-fingerprint/aggregate checks and
  whitespace checks passed. Remote CI is checked after push; the preceding
  run could not start because of the GitHub account billing lock.
- Interview explanation: “I implemented multiple target regions sharing one
  context pass, proved hidden patches cannot leak into predictions, and made
  resumed training match an uninterrupted run exactly. The synthetic mechanics
  work; a controlled real-data quality comparison is next.”

## November 7, 2026

- Resumed the unfinished spatial-pooling runner. Fixed its synthetic exposure
  fixture and completed declared execution, interruption recovery and cache
  replay. A changed evaluation recipe now fails before image indexing or cache
  creation. Cached cell means, image-specific shuffled layout and RGB statistics
  must agree with their declared relationships, beyond content checksums.
- Added repeated global means to match the four-region classifier width without
  location information, plus a shared six-statistic RGB classifier baseline.
  Every view uses the same frozen forward pass, original fitting order and
  class-stratified folds. Saved all fold classifiers with exact feature/subset
  identity, score reproduction and no-refit missing-head failures.
- Committed the prospective recipe before real-image outcomes. On 500 original
  fitting rows, prediction-only quadrants score 25.40%, matching random 25.27%,
  repeated global means 25.67%. Layout shuffling hurts trained/random sources by
  5.13/5.73 points. This establishes no trained-feature or spatial-pooling gain;
  encoders may have pretrained on scoring images. No new held-out score.
  [All controls and reproduction](experiments/SPATIAL-POOLING-2026-11-07.md)
- The real run indexed exactly 500 fitting images once. A second invocation
  reproduced the report from all 130 saved heads with image access, encoding,
  encoder training and both ridge-fitting paths disabled. All 358 original
  experiment artifacts and all 132 new artifacts retained their hashes on
  replay. No private data, paid compute or public feature/model artifacts.
- Verification: all 263 local tests passed on Python 3.12.14 (507.211 s),
  including the previously unfinished spatial workflow. Seeded mask demo,
  three-step synthetic training, aggregate/fold arithmetic, declared source
  fingerprints and whitespace checks passed. Remote CI is checked after push;
  the previous run could not start because of a GitHub account billing lock.
- Interview explanation: “I compared spatial embeddings with random,
  shuffled-layout and repeated-mean controls. Layout helped random encoders too,
  so I kept the negative result. Every fold's score reproduces from saved
  weights without refitting.”

## November 5, 2026 — interrupted work, verified November 7

- Six local commits added fixed quadrant pooling, deterministic image-specific
  layout permutations, paired extraction, verified fitting-only sources,
  immutable feature caches and stratified ridge cross-fitting. The drawn target
  was eight; this run stopped before completing the runner or pushing. Those
  six commits retain their original dates and were carried into the November 7
  verification and push. No November 5 real-image spatial outcome is claimed.

## November 4, 2026

- Added explicit RGB mean/population-standard-deviation controls, continuous
  ridge reconstruction with fitting-only normalization, and fixed-fold scoring
  with a fitting-input permutation control. Synthetic checks cover known linear
  signals, constant targets, per-fold fitting boundaries, invalid inputs, RNG
  preservation and control failure. The verified runner preflights completed
  model/feature provenance before indexing the original fitting images.
- Added immutable aggregate caches, recursive source fingerprints and a declared
  protocol CLI. Synthetic integration tests cover exact fitting reads, corrupted
  inputs, no-image/no-fit replay, protocol mismatch, protected outputs and
  failed-save cleanup. Committed the real-data protocol before outcomes.
- Ran all ten frozen sources on the same 500 original fitting images and five
  fixed folds. Mean reconstruction R² is .822 prediction-only, .604 penalty and
  .934 random, versus negative permuted-fitting controls. The penalty's residual
  effective rank remains 2.22. This weakens a simple linear-color explanation
  for the previous accuracy drop; it establishes no downstream improvement.
  [Methods, results and reproduction](experiments/COLOR-RECONSTRUCTION-2026-11-04.md)
- Verified exact 500-row image indexing and byte-identical cache replay with
  reconstruction fitting, model training, extraction and image indexing disabled.
  All 358 original experiment artifacts retained their hashes. No new validation
  or test image tensors, private data, paid compute, or public model/feature
  artifacts. All 244 local tests passed (533.591 s), including ten new tests;
  seeded mask demo, three-step synthetic training and whitespace checks passed.
- Interview explanation: “I checked a simple explanation for concentrated
  embeddings using six image statistics and a shuffled control on fixed folds.
  The results narrowed the hypothesis without turning a diagnostic into an
  accuracy claim, and the complete measurement replays without refitting.”

## November 3, 2026

- Added a crossed variance decomposition and same-mask prediction controls.
  The fitting-image CLI verifies both arms' completed checkpoints and compares
  them with matching seeded random models. Synthetic checks cover analytical
  decompositions, prediction reassignment, invalid inputs, exact fitting reads,
  checkpoint mismatch, and preservation of saved artifacts and RNG.
- Two local CPU runs on the 500 original probe fitting images produced identical
  JSON and preserved 358 original artifact hashes. Between-image variance grew
  from 0.176 to 1.867 with the penalty while full-image effective rank fell from
  3.53 to 1.88. Predictions from the aligned image reduced loss across the 24
  trained seed–mask pairs. The audit covers fitting rows and leaves the cause of
  the earlier accuracy drop open. [Methods and results](experiments/OBJECTIVE-REPRESENTATIONS-2026-11-03.md)

## November 1, 2026 — completion of the October 30 run

- Reported the frozen objective experiment evaluated October 31: variance/prediction AdamW 22.13%/29.20%, primary −7.07 points. Ridge and kNN also worsen; random/pixel controls remain close to prediction-only. Published aggregates, paired errors and a reproducible figure, without claiming a useful-feature gain.
- All 280 candidate states, 40 selected linear heads and 10 indices replay; real replay disabled fitters, training, neighbor selection, extraction and raw-image indexing, reproduced the summary and preserved 358 artifact byte hashes. The original reservation is now observed; retained history is 3,246 rows with 1,754 unused. All 228 local tests, demo/smoke and whitespace checks passed. Official test reserved; no paid compute or raw/model artifacts published.
- This triggered run crossed calendar boundaries. Commits retain their actual timestamps; no backdated or empty history was created.
- Interview explanation: “I tested a plausible anti-collapse objective with fixed data, initialization, controls and frozen evaluation. It hurt accuracy by seven points, so I kept the negative result and a complete replay trail instead of claiming that higher variance meant better ML.”

## October 31, 2026 — continuation of the October 30 daily run

- Finished all six real-image objective budgets at 2,223 updates/8,892 draws each. Three paired actual image-order journals, reconstructed initial/mask hashes and 29,472 trainable parameters agree. Published training-only checkpoint/order hashes and fixed final-window component diagnostics. The 500-row reservation remains unobserved; no downstream gain claimed. All 228 local tests, mask demo and synthetic smoke passed; audit uses no training/image indexing.

- Added explicit tuning/evaluation CLI modes and evaluation-grid validation. Four synthetic frozen-evaluation checks and three candidate-selection checks pass, including CLI select-before-observation and identical evaluate/reuse outputs. Locked the complete 75-file prospective protocol while retaining the original 500-row reservation and 2,746-row observed history; preparation ran with image indexing disabled. No new real-image objective outcome inspected before the lock.

- Connected frozen objective scoring, shared-control aggregates and paired linear/kNN errors. Three synthetic integration tests pass for selection/observation ordering, interrupted fresh extraction, unchanged selection/exposure on recovery, and byte-identical replay with fitting, training and image reads disabled. Changed fresh features cannot replace the prior summary. No real-image objective result yet.

## October 30, 2026

- Added conservative observation registration before fresh image indexing or cached fresh-feature reads. All five workflow checks pass, including two new cases for receipt interruption/recovery, observed-row retention and changed candidate/receipt refusal. A partially written exposure bundle cannot open the fresh gate until its matching receipt exists.

- Added tuning-only selection that saves and reproduces every AdamW/ridge candidate, including losing states, and shares pixel/random controls without duplicate fitting. Two candidate-cache tests and the three-test feature/tuning workflow pass; selected linear/kNN states and report hashes are locked before any observation. Partial-report recovery reuses verified states; changed losing scores are rejected.

- Added source-specific objective feature caches with one shared random control per encoder seed and one shared pixel source. Two synthetic workflow tests pass for eight unique feature extractions, no-image cache replay, wrong-objective/content refusal and an explicit fresh-image gate. No new real-image scores.

- Added an objective-only feature comparison boundary with shared random/pixel controls. Two synthetic tests verify exact examples, checkpoint distinction, matched architecture/budget/extraction and unchanged input/RNG; confounded objectives, seeds and recipes fail before fitting. The downstream workflow is still being connected.

## October 29, 2026

- Added aggregate loss-component audits and explicit prepare/train/audit CLI
  modes. Three more synthetic tests verify no-image/no-fit replay, finite and
  consistent enabled-loss terms, protected/idempotent outputs and all CLI modes.
  **All 214 local tests passed**, plus the seeded mask demo, CLI help and both
  objectives' three-step synthetic smoke plus one resumed step. The smoke
  wrapper initially used the public trainer's plural completed_steps key; using
  the synthetic report's actual completed_step field fixed the wrapper only.
- Locked 67 code/data/history/recipe source pins and replayed the real complete
  exposure ledger: 2,746 observed rows, 2,254 unused. Reserved 500 new rows
  without image indexing and reproduced preparation through the published CLI.
  These rows remain unscored/unobserved, not new exposure. No real-image objective
  training, feature fitting, new accuracy, official-test use, paid compute or
  public image/model artifacts. Downstream comparison/observation gates are next.
- Interview explanation: “I built a controlled experiment runner that holds
  initialization and actual image order fixed, recovers interrupted arms, and
  distinguishes training diagnostics from downstream evidence. I reserved new
  evaluation rows without looking at them; no model-quality gain is claimed.”

- Connected bounded two-arm training and recovery with an immutable recipe/
  reconstructed-initialization receipt and actual image-order replay. All seven
  objective-run tests pass, including matching initial tensors and masks observed
  in the synthetic trainer, interrupted-arm recovery, training-only sampling,
  unchanged caller RNG, no-image/no-training retries and all-arm preflight. An
  initial test exposed interleaved report/checkpoint preflight; the runner now
  verifies every checkpoint before replaying any report. No real-image run yet.

- Added objective-comparison preparation that verifies all experiment modules,
  dataset/split/fitting-selection bytes and original exposure sources before
  reserving fresh rows. Three synthetic tests pass for image-free/idempotent
  reservation, unchanged caller RNG, protected evidence and malformed contrast,
  runtime/source/history rejection. No new observed rows, models or scores.

## October 27, 2026

- Final local verification: all **204 tests passed**, the seeded mask demo
  passed, and both historical and regularized synthetic runs completed three
  steps plus one resumed step. No real-image objective experiment, new accuracy
  score, official-test use, paid compute or public model/data artifact was added.
- Interview explanation: “I added an experimental penalty on variation between
  image embeddings, checked that variation among patches alone cannot satisfy
  it, and bound training/recovery and frozen features to the declared objective.
  Whether it improves classification still needs the controlled comparison.”

- Frozen encoder and feature readers now retain/validate objective provenance,
  rejecting missing/unknown fields and invalid or ambiguously disabled penalties.
  Three new fixture tests verify frozen feature round trips, unchanged checkpoint
  bytes/RNG/training-row boundaries, and refusal of malformed recipes before
  sampling or output replacement. Variance overflow and false config objects
  are also rejected. Added the prospective matched-comparison recipe; its
  source-lock/reservation/evaluation driver remains next, before real-image
  objective training or a new downstream-quality claim.

- Connected the objective to CIFAR-10 training and the chunked budget driver,
  including CLI options, recipe-bound resume/cache identity and separate loss
  diagnostics. Four new synthetic-fixture tests verify exact continuous/resumed
  states, training-only sampling, immutable checkpoints on changed objectives,
  chunk/cache replay and both CLI paths. No real-data quality result is claimed.

- Integrated the opt-in objective into synthetic training and CLI checkpoints.
  Four new tests verify exact split-versus-continuous model/optimizer/RNG state,
  separate loss terms, default historical identities, refusal of changed resume
  objectives or single-image batches, and the real CLI. No public images or
  downstream scores were used.

- Added an opt-in between-image variance hinge on visible-context mean embeddings,
  with separate prediction/penalty terms and a zero-weight historical default.
  The model can expose its already-computed visible tokens without a second
  encoding pass. Four focused synthetic tests cover the variance equation,
  spatial-only variation, useful gradients, stopped teacher/hidden-pixel gradients,
  unchanged default outputs/RNG and invalid inputs. Training integration is next;
  this objective alone establishes no useful embeddings or accuracy improvement.

## October 25, 2026

- Executed the fixed-mask audit on the original 500 fitting images for six
  completed scale/seed checkpoints and matching random controls. Trained mask
  variance fractions are 1.28–1.98%; full/masked CKA is 0.9819–0.9851. Mean-of-view
  effective rank remains 3.20–3.85. These four-mask endpoint statistics do not
  establish robustness, useful features or accuracy gains. Published aggregate
  report/equations/control definitions in experiments/MASKED-CONTEXT-2026-10-25.md.
- All **189 local tests passed**, plus the mask demo and three-step synthetic
  training smoke. Real cache replay with raw image access, training and diagnostic
  recomputation disabled reproduced byte-identical output. No held-out images,
  new downloads, paid compute, private data or model artifacts were published.
  The official test stays reserved; next predeclare one objective intervention.
- Interview explanation: “I isolated changes caused by pooling fewer patches
  from changes caused by removing hidden patches from attention. The low-rank
  picture persisted, so I reported the diagnosis without calling it better ML.”

- Integrated masked-context diagnostics into the training-only scale audit and
  CLI with a separate cache-mode identity. Declared geometry is shared across
  trained and exact-initialization random arms. All five audit integration tests
  pass, including exact training-only image access, unchanged checkpoint bytes
  and RNG, image-free replay and refusal to reuse a masked cache as a full-image
  cache. CLI help checked; no accuracy evaluation or training occurs.

- Added fixed-mask context diagnostics comparing full-image pooling, visible-subset
  pooling of full-attention tokens, and raw-visible-patch re-encoding. The subset
  control deliberately retains full-image attention and cannot serve as a leak-free
  training context. Reports separate mask variation within an image from variation
  between image means. Three synthetic tests pass for deterministic views, the
  variance identity, hidden-patch isolation, state/RNG preservation and invalid inputs.
  No real-data or quality result is claimed in this first implementation step.

## October 24, 2026

- Ran the aggregate audit on the original 500 fitting images for all six
  completed scale/seed checkpoints and matching random controls. Context
  effective ranks are 3.25–3.88 (numerical rank 31); student/teacher endpoint
  CKA is 0.9935–0.9976. These diagnose concentrated variance and current
  agreement, not useful features or stability over time. The earlier weak
  classification results remain unchanged. Published aggregate-only evidence
  and interpretation in experiments/STABILITY-2026-10-24.md.
- All 185 local tests passed, plus the mask demo and three-step synthetic
  training smoke. Real cache replay with image reads, training and diagnostic
  recomputation disabled was byte-identical. No new held-out rows, images,
  features, weights or private data were published; official test is reserved.
  The next step checks full-image versus masked-context variation on training
  rows before predeclaring one objective/normalization intervention.
- Interview explanation: “I separated variation within an image from variation
  between images, checked student/teacher agreement, and reported concentrated
  representations without treating diagnostic statistics as accuracy gains.”

- Added a CLI and atomic aggregate-report cache bound to source/data/checkpoint,
  code and runtime identity. Two new integration checks prove image-free,
  calculation-free replay, stale-code/corrupt-report refusal, protected evidence
  and cleanup after failed atomic replacement. All four audit integration
  tests pass; CLI help works. The checksum is not producer authentication.

- Connected stability diagnostics to the completed amplitude experiment using
  only its original fitting images. The audit compares context/teacher and
  matching initialization controls, spatial/pooled geometry and parameter gaps;
  pixel geometry is shared. Two synthetic integration tests verify exact
  training-only image reads, unchanged checkpoint bytes and caller RNG, no
  retraining, and rejection of changed weights before image access.

- Added named student/teacher parameter-gap diagnostics with separate buffer
  equality checks. Two new tests check the expected EMA interpolation of a
  known gap, unchanged state/RNG, missing or incompatible parameters and a
  zero-norm reference. Six stability tests pass. An endpoint gap cannot measure
  temporal stability or prove the training EMA updates were correct.

- Added the full-image token variance decomposition: within-image variation
  versus between-image pooled variation, with existing pooled geometry metrics.
  Two new tests demonstrate that large spatial variance can hide identical image
  means, verify the population variance identity and check degenerate/invalid
  inputs. All four stability tests pass; no quality threshold is invented.

- Added aligned pooled-feature RMSE, cosine and centered linear CKA diagnostics.
  Two synthetic tests verify row-order sensitivity, translation/rotation/scale
  invariance of CKA, undefined degenerate ratios, invalid inputs and unchanged
  caller tensors/gradients/RNG. Similarity does not establish useful features
  or stability across training time. No held-out images or scores were used.

## October 22, 2026

- Executed frozen amplitude evaluation on the predeclared 500 new rows,
  excluding all 2,246 earlier observations. Trained .02 / 1.0 AdamW means:
  25.53% / 26.51% (primary −0.98 points); matched random: 25.38% / 26.60%.
  Ridge favors 1.0; .02 improves kNN against 1.0 but remains below pixels.
  No broad trained-feature advantage or winning amplitude is established.
- Audited 60 linear artifacts (52 unique states), 13 neighbor indices and all
  candidate results. Real replay with training, raw-image reads, extraction,
  linear fitting and neighbor tuning disabled reproduced a byte-identical
  summary. All 175 local tests, mask demo, three-step synthetic training smoke
  and whitespace checks passed. CI is checked separately after the push.
- Published aggregate metrics, paired class errors, recipe/checkpoint/order
  hashes and training windows. Raw images, row selections, training journals,
  feature/weight/index artifacts and source bundles remain ignored. The new
  source-pinned ledger conservatively retains 2,746 observed validation rows
  and 2,254 remaining; original history files are unchanged, test is reserved.
- Interview explanation: “I isolated positional amplitude at equal capacity
  and matched image order, locked classifiers before fresh evaluation, and
  reproduced the result without fitting. The primary metric got worse and
  random controls stayed close, so I reported the negative result.”

- Completed all three predeclared .02 training runs at 2,223 updates, with
  one CPU thread and no paid compute. Replayed the pinned scale-one runs:
  each paired journal has exactly the same actual image order, 8,892 draws
  and 8,061–8,112 unique training images. Both arms have 29,472 trainable
  parameters. Added an aggregate-only no-image/no-training audit command;
  its synthetic test passed. Published checkpoint/order hashes and 100-step
  diagnostic windows. Finite losses/gradients are not evidence of quality.

- Added frozen scale evaluation: shared pixel heads, exact-initialization random
  controls, full saved-candidate/state audits, locked selections, paired
  small-minus-one comparisons and source-replayed exposure extension. Before
  fresh extraction, persist a conservative observation receipt; interrupted
  attempts keep those rows consumed. Three synthetic workflow tests pass for
  lock/receipt ordering, no-fit/no-image byte-identical replay, interrupted
  recovery and tampered-feature/receipt refusal with prior output preserved.

- Extracted the complete neighbor selection-cache workflow for reuse in scale
  evaluation and the existing position driver. It now checks the selection
  context/rule, every candidate score, adjacent artifact path and every partial
  state tensor. Two focused tests and all three position-driver regressions
  pass; cache replay cannot retune or silently substitute an alias index.

- Added a source-pinned amplitude training driver with bounded checkpointed
  chunks, exact .02/1.0 capacity and actual image-order checks, and refusal to
  overwrite historical evidence. Two synthetic workflow tests pass: completed
  caches replay without training/images; altered journals, source bytes, missing
  reuse caches and unsafe output locations fail before starting new training.
  Real scaled training and downstream evaluation remain pending.

## October 20, 2026

- Final verification: all 167 local tests passed; the seeded mask demo and
  three-step scaled synthetic training smoke passed with finite loss. Real
  preparation replay retained the pinned reservation and equal parameter counts.
  No real-image training or fresh-row classification scores were produced.

- Predeclared fixed-position .02 versus 1.0 at equal width/capacity, retained
  original source/code/checkpoint pins and added a no-image reservation preflight.
  The real check recreated the same 500 unscored rows while retaining all 2,246
  observed rows; both arms have 29,472 trainable parameters. The synthetic
  preflight check verifies idempotence, protected evidence and stale-source /
  conflicting-output failure preservation. Real scaled training/evaluation
  remain pending; no new accuracy result or official test use.
- Interview explanation: “I separated positional amplitude from encoding type,
  preserved exact initialization and reproducible resume, and required matched
  baselines and fresh held-out rows before judging whether the change helps.”

- Added positional-amplitude comparison/audit APIs with shared pixel heads,
  matched random controls and fixed non-scale configuration. Synthetic checks
  reproduce 15 saved classifier states without refitting, preserve sources/RNG,
  and refuse confounded mode/depth/budget/seed/row/pixel/checkpoint changes before
  fitting. This is comparison infrastructure, not a measured accuracy result.

- Wired positional scale into training/budget CLIs and random feature
  extraction. Checkpoint extraction retains the recorded scale. Synthetic CLI
  checks compare continuous and resumed full states, reject a changed scale
  before image sampling/output replacement, and preserve feature provenance.

- Added a nonnegative positional-signal scale shared by the encoder, teacher
  and predictor. Scaling occurs at use time, keeping initialized weights and
  RNG identical across scale arms. Default math and serialized historical
  configuration identities are preserved. Zero is an explicit no-position
  ablation. Focused synthetic checks cover both position modes, exact encoder
  math, hidden-pixel/teacher gradient boundaries, and invalid scales. No new
  real-image model scores are claimed.

## October 19, 2026

- Final local verification: all 160 tests passed (including ten exposure tests),
  the seeded mask demo and three-step synthetic training smoke passed, and the
  real source-bound CLI recheck reproduced the 2,246/2,754 observed/remaining
  counts. Official test remained reserved; no new representation accuracy claim.

- Added pinned-bundle extension retaining every original file/hash and source
  union, with idempotent duplicate registration and protected prior snapshots.
  Ten exposure checks cover this and the earlier source/reservation/workflow
  behavior. A first temporary-path assertion needed canonical path comparison
  on macOS; production evidence already used resolved paths.
- Replayed six real source selections: 1,746 observed rows through October 15,
  2,246 through October 18, and 2,754 remaining (275–277/class). An independent
  source traversal matches the flat union. The old collector's depth refusal
  was reproduced without weakening its guard. A 500-row reservation smoke
  excludes all history and remains unscored; no image sampling or classifier
  fitting occurred. Published aggregate hashes/counts only; bundles stay local.
- Interview explanation: “I retained the evidence of every recorded validation
  selection and replayed it before reserving new rows, so later experiments
  cannot silently forget earlier observations.” Model quality is unchanged.

- Integrated pinned-ledger reservation with the existing selector, feature
  loader and frozen scoring pipeline. Two workflow checks passed: pinned-source
  and expected-ledger failures, protected input files, atomic disk-error rollback,
  no-image selection, no fresh-row fitting, and unchanged AdamW/ridge states/RNG
  through source-verified scoring. No new real model/feature scores were measured.

- Added version-three balanced reservations over the flat ledger. Observed later
  selections retain source roots/hash and replay without recursively embedding
  history. Six sequential synthetic rounds preserve all ancestor rows, fitting
  rows and disjointness beyond the old depth bound; forged sources/roots/rows and
  legacy nesting are rejected. Historical v1/v2 fingerprints remain unchanged.

- Added a source-file-pinned build/recheck CLI, atomic bundle writes, read-only
  inspection and aggregate per-class capacity. Four exposure tests pass,
  including changed-byte/missing-file refusal, dataset identity, protected source
  paths and preservation of previous output. Bundles retain local evidence paths
  under ignored runs; no original selection is rewritten.

- Added flat validation exposure ledgers that replay original pilot/confirmation
  protocols, retain ancestor sources once, and derive the union from their exact
  selected rows. Two synthetic checks passed for deduplication, source/RNG
  preservation, aggregate capacity, and rehashed tampering/missing/cyclic sources.
  No images, fitting or new quality result. Later reservations and CLI are next.

## October 18, 2026

- Executed the declared position comparison: three new fixed-position runs at
  2,223 updates, shared actual image order with three reused learned-position
  models, exact-initialization random controls and 500 fresh confirmation rows
  excluding 1,746 observed rows. Trained fixed/learned-position/random-fixed
  AdamW means 29.04%/27.47%/28.93%. Broad learned advantage remains unproven;
  pixels still lead kNN. Reproduced 60 linear artifacts (52 unique) and 13
  neighbor indices, including candidate scores and paired fresh errors.
- Real cache-only replay with training/extraction/fitting/raw images disabled
  is byte-identical. Its first default-path attempt exposed an evaluation path
  pointing at the previous date; corrected it and added a default-path workflow
  check. No model/selection/metric changed. Full local suite 149 passed before
  that correction; all three driver checks passed afterward. Mask/demo smoke
  checks passed. Public result JSON is aggregate-only; real artifacts stay local.
- Current reservation ancestry now covers 2,246 observed rows and refuses
  another nested round. Next work needs a flattened, source-verified exposure
  ledger; do not omit earlier observations to get around the bound.
- Interview explanation: “I controlled initialization, sampled data and training
  budget while changing positional encoding, then replayed saved classifiers
  on new rows. The fixed-position model improved one comparison, but its random
  control stayed close, so I kept the limitation in the results.”


- Completed position evaluation with shared baselines, saved-state/candidate
  audits, a pre-confirmation classifier lock and paired fresh errors. Synthetic
  end-to-end check verifies lock-before-extraction, cache replay with all
  fitting/training/image access disabled, and corrupt-cache output preservation.
  No real scores were inspected before this workflow was committed.

- Prospectively declared the width-32 learned-versus-fixed position experiment:
  three seeds, 2,223 steps, exact non-position initialization/image order, shared
  old tuning recipe and 500 fresh rows excluding 1,746 observed examples.
  Added pinned training/cache driver; synthetic cache/order/tamper check passed.
  This declaration precedes new training and scoring; no result is claimed here.

- Added paired frozen-head confirmation and a saved-feature CLI. Two synthetic
  tests verify known recoveries/regressions, unchanged states/source bytes/RNG,
  no image reads or fitting, and rejection of changed/reordered fresh sources
  before restoring a classifier. This measures paired errors, not seed uncertainty.

- Added fixed-architecture position comparisons and saved-state auditing,
  sharing the existing width comparison fitter without changing its schema.
  Two synthetic tests verify shared pixel fits, exact state/paired/aggregate
  replay and pre-fit refusal of changed width/depth/budget/seed/examples.
  Fixed buffers change capacity; this is not yet a measured quality result.

- Exposed position choice through both public-data training entry points and
  random-feature extraction. Two additional CLI tests verify continuous/resumed
  equality, changed-mode rejection before sampling/checkpoint replacement,
  extraction metadata and refusal to override a recorded checkpoint choice.

- Integrated optional fixed spatial buffers into context/target/predictor while
  preserving default initialization, RNG draws and historical serialized keys.
  Canonical model-config serialization is shared by training and extraction;
  synthetic artifact fixtures use that wire contract. Two model tests verify
  matched non-position weights, no hidden-pixel gradients, fixed/EMA buffers,
  exact resume and mode-change rejection. Default/capacity checks also pass.
  All nine historical width-training caches reproduced with image sampling
  disabled, preserving their old config/capacity/journal identities.

- Added a deterministic row/column sinusoidal encoding with a documented
  formula and bounded dimensions. Two tests verify origin/axis/frequency
  ordering, independent tensors, finite float32 output and unchanged RNG.
  This foundation alone changes no existing model or quality result.

## October 16, 2026

- Linux CI exposed a too-strict bitwise comparison between 64+1-row and
  65-row matrix products in the new retrieval test. Replaced only that score
  assertion with float32 rtol=1e-6/atol=1e-7; exact row-identity, stable ties,
  source immutability and RNG checks remain. This required a fifth repair
  commit beyond the drawn four; it changes no model/index artifacts.

- Added matched neighborhood comparisons with common-depth overlap and exact
  shared/distinct row IDs, plus representation switching in the offline viewer.
  Split/query/label mismatches and edited comparison metrics are rejected.
  Two synthetic comparison tests passed. Restored real learned/random/pixel
  indices on 20 observed tuning rows: top-one overlaps 25% / 15% / 15%.
  No fitting, retuning, new confirmation exposure or official-test evaluation.
  Safari representation and query changes update tables and comparison text.
  All real reports remain ignored/local; this makes no new accuracy claim.
  Final local checks: all 137 tests passed, six explorer tests passed again
  after the final renderer change, mask demo and three-step synthetic training
  smoke passed. Git diff whitespace check passed.
  Interview explanation: “I made a source-verified viewer to inspect what learned
  embeddings retrieve and where they differ from random features and pixels,
  while keeping the evaluation split and fitted neighbor indices fixed.”


- Added an offline HTML explorer with query selection, ranked neighbor table,
  limitations and expandable provenance. Strict report checks, inert escaped
  JSON, text-only DOM insertion and a hashed-script CSP prevent report content
  from becoming executable markup. Two renderer tests cover malformed rows,
  injection text, CSP integrity and preservation of earlier output on failure.
  Opened the synthetic report in Safari: populated controls/table and visual
  layout verified with the offline CSP active.

- Added a source-verified neighborhood report/CLI that restores saved indices
  without refitting and maps neighbors to official fitting-row identities. Two
  synthetic workflow tests cover rank/order, fingerprints, mutation rejection,
  confirmation refusal and operation with raw-image reads disabled.

- Exposed ranked frozen-neighbor positions and cosine similarities, sharing the
  existing classifier normalization/tie rules. Four neighbor tests verify exact
  retrieval across a batch boundary, zero/tied vectors, unchanged sources/RNG
  and unchanged classification behavior.

## October 15, 2026

- Final local checks: 130 tests passed, followed by two updated width-workflow
  tests after adding no-refit replay of every neighbor candidate. Mask demo and
  three-step synthetic smoke passed. The cached real summary remains byte
  identical with all training/extraction/fitting/raw-image access disabled.
  Interview explanation: “I controlled initialization and data while changing
  model width, then checked both optimized heads and frozen neighborhoods on new
  examples. Wider was not consistently better, so I kept the mixed result.”

- Executed the committed width protocol: three widths x three seeds at 2,223
  steps, reusing the three verified width-32 models and training six wider ones.
  Exact image order matches. Reproduced 84 linear artifacts (76 unique states)
  and 19 neighbor indices; scored 500 fresh rows excluding 1,246 declared earlier
  rows. Learned AdamW means 28.16%/27.80%/25.47%; wider did not consistently help.
  The 32-D AdamW head exceeds random/pixels here; ridge/kNN still favor pixels.
  Published aggregate-only results and source-pinned workflow. Real cache-only
  retry with training, image reads, extraction and fitting disabled is byte
  identical. No general learned advantage, width winner or official test claim.

- Added no-refit neighbor confirmation using shared source/ancestry checks with
  linear probes. Synthetic checks preserve saved index/statistics/source bytes
  and RNG, reject altered/overlapping fresh rows before loading state, and verify
  unchanged normalization/count choice. Existing confirmation checks still pass.

- Added controlled-width fitting and saved-state auditing with exact
  initialization-matched random encoders and shared pixel classifiers. Two
  synthetic checks verify shared fit counts, reproduced selected states/paired
  errors and rejection of changed budgets, architecture, seeds, pixels or rows.
  This verifies comparison mechanics, not an observed quality improvement.

- Declared the fixed 32/64/96-width experiment before new training/scores:
  three seeds each, 2,223 steps, same mask/optimization/image order, exact
  initialization-matched random controls, shared probe grids and kNN counts.
  Reserved 500 fresh rows excluding all 1,246 observed rows. Added a recoverable
  driver and capacity accounting; synthetic width-order/cache check passed.
  The three already-complete width-32 runs are reused at their exact budget.

- Added shared width/head/encoder-depth/predictor-depth options to both public
  training CLIs. A real synthetic-fixture CLI run at width 64 / eight heads
  resumes exactly like four continuous steps and rejects a changed width before
  image sampling or checkpoint replacement. Historical default config unchanged.

- Added exact context/EMA-target/predictor parameter accounting and a labeled
  persistent FP32 memory lower estimate. Local RGB training is bounded before
  model allocation (width <=128, <=8 heads, encoder <=4 and predictor <=2 blocks);
  Boolean dimensions are rejected. Model/capacity tests passed, with RNG
  preservation and exact counts across widths 32/64/96. No compute equality claimed.

- Added saved-feature neighbor selection/restore CLI with fixed split/source
  verification, explicit no-retuning restore mode and protected earlier states.
  End-to-end synthetic check passed: no raw-image reads, unchanged restore,
  corrupted held-out features rejected and prior outputs preserved. Help works.

- Added tuning-only neighbor-count selection and atomic source-bound saved
  indices. Five neighbor checks passed, including exact restore without fitting,
  changed sources/state and confirmation-as-tuning rejection. Saved vectors,
  labels and normalization remain local model artifacts; public outputs contain
  aggregate scores/provenance only.

- Added a bounded frozen cosine kNN classifier with training-only normalization,
  deterministic row/vote ties, zero-vector behavior and unchanged inputs/RNG.
  Three synthetic checks passed. This tests embedding neighborhoods without an
  optimized linear head; it is not yet evidence of improved representations.

## October 14, 2026

- Added complete-journal fixed-window diagnostics and an optional Matplotlib
  renderer bound to exact published journal bytes/recipes. Two synthetic tests
  cover partial-tail windows, unchanged inputs, missing steps, changed sample
  order, non-finite/negative values and invalid bounds. Generated and visually
  inspected the six-run plot/aggregate points. Ribbons are seed ranges, not
  confidence intervals. Changing loss/token spread does not establish useful
  embeddings or exclude pooled-feature collapse. Matplotlib 3.11.2 used locally.

- Completed six 2,223-step runs with matched image order, compared the same
  500/200 pilot and scored 72 fixed selected states on 500 new confirmation
  examples excluding 746 observed rows. Fresh learned 2x2 / 4x4 / random / pixel
  AdamW means: 24.24% / 23.11% / 24.11% / 25.73%; pixel ridge 30.20%. All states,
  old scores, selection rules and paired errors reproduce. Real cache-only retry
  disabled training, sampling, extraction and fitting. 114 tests passed. No
  learned advantage, official test or paid compute is claimed. Published metrics
  and provenance only; actual journals/weights/features/classifiers remain local.

- Committed the prospective longer-budget protocol and driver: six 2,223-step
  runs, two masks across three encoder seeds, unchanged optimization recipe,
  matched actual image order, and 500 new confirmation rows excluding all 746
  previously observed rows. Synthetic repeated-mask/cache/preflight checks
  passed. New real-data training and scores follow this declaration.

- Added bounded multi-chunk training budgets with complete-journal/image-order
  verification, partial recovery and a no-training cache mode. Three synthetic
  checks reproduce a continuous trajectory, reject changed recipes/budgets or
  altered sampling order, and reject incomplete/legacy caches. CLI help works.

- Added periodic atomic checkpoints with an accumulated diagnostic journal.
  Simulated interruption and resume reproduce uninterrupted weights, optimizer,
  RNG and full history exactly. Malformed journals/intervals fail before image
  sampling; legacy checkpoints preserve the explicit missing prefix. Eight
  focused public-training tests passed.

- Added bounded confirmation ancestry: later rounds exclude previously scored
  confirmation rows and every earlier tuning ancestor, preserve the original
  fitted training rows, and reject corrupted or over-deep ancestry. The existing
  version-two format and historical pilot identities remain compatible.
  Focused confirmation checks passed.

## October 13, 2026

- Executed the committed frozen pretrained protocol on the exact existing
  500/200 pilot. JEPA/random/pixel/pretrained AdamW means: 26.67%/25.17%/28.00%/
  72.50%; ridge: 27.00%/24.50%/30.00%/75.50%. Reproduced all 16 selected
  classifiers and paired errors. A cache-only retry with extraction/refitting/
  sampling disabled produced byte-identical output; corrupt-cache copy failed
  without replacing its summary. Full local suite: 104 tests. Published
  aggregate metrics/provenance only; no images/weights/features/probes.
  One initial manual cache check omitted the required one-thread setting and
  was rejected; the correct runtime succeeded. No official test or paid compute.
  Interview explanation: “I added a pretrained transfer reference, matched the
  downstream budgets and reproduced every selected state. The quality gap gives
  me a measurable target for improving JEPA, without claiming an objective-only
  comparison or an embedding advantage.”

- Added no-refit transfer audit and the committed experiment driver. Selected
  states, reported candidate grids/rules, paired errors and seed aggregates
  must reproduce before summaries are written. Synthetic audit/cache checks
  passed, including reuse with fitting/extraction disabled and a corrupt cache
  preserving earlier output. Historical input bytes are pinned prospectively.
  The driver’s CLI help works; real-data execution follows this commit.

- Added the saved-feature transfer CLI with fixed-data verification, atomic
  reports and bounded classifier grids. Its synthetic end-to-end check passes:
  no raw-image reads, unchanged source bytes, all four arms fitted, and corrupt
  held-out labels rejected before fitting or replacing an earlier report.
  CLI help works.

- Added four-arm transfer comparison with exact ordered examples, identical probe
  budgets/seeds, ridge fitted once per arm, saved-state reproduction and paired
  errors. Two synthetic tests pass; they verify eight fits for two seeds and
  rejection of altered sources/confirmation rows before fitting. Architecture,
  supervision, resolution and width differences are explicitly reported.

- Added bounded offline selected-example extraction and its CLI. Three synthetic
  checks verify exact indices/labels, train-file namespace only, rejected test
  access/bad manifests/bounds before sampling, and prior output surviving failure.
  CLI help works. No raw images, weights or features are committed.

- Bound pretrained feature artifacts to exact named weights, torchvision runtime,
  full transform metadata, 512-D output and extraction bounds. Seven feature
  tests pass, including existing pixel/confirmation paths and rejection of
  altered pretrained provenance, dimensions and mutable metadata copies.

- Added offline loading of the exact named ResNet-18 weights, frozen 512-D
  extraction, finite-state checks, per-submodule mode restoration and caller RNG
  isolation. Eight focused tests pass; one synthetic-image smoke using the
  official local weight file produced finite 1x512 output. No CIFAR scores yet.

- Added optional pinned torchvision preprocessing: deterministic 32x32 uint8
  RGB to the named ImageNet 256-resize/224-crop recipe. Four synthetic tests
  pass for channel scaling, batch isolation, input bounds and unchanged inputs/RNG.
  CI installs the CPU torchvision build; no weights are downloaded in tests.

- Declared the frozen ImageNet ResNet-18 transfer baseline before extraction or
  scores. Fixed the already-observed 500/200 pilot, shared probe grid/seeds,
  artifact verification and explicit architecture/pretraining confounds.
  Protocol inspected against official torchvision 0.23 documentation.

## October 12, 2026

- Executed the committed 24-state confirmation protocol on 500 new balanced
  validation rows, excluding all 246 previously evaluated rows and preserving
  the original 500 fitted training rows. Learned mean_std / matching-random /
  pixels AdamW means: 25.67% / 32.73% / 28.20%; default mean and 4x4 mean both
  24.47%. All original states/scores reproduce; no normalization, classifier
  or settings were refitted/selected. A reuse-only retry with image extraction,
  sampling and fitting disabled produced a byte-identical report. A deliberately
  corrupted cached feature was rejected while preserving prior output.
  Published aggregate counts/configuration/provenance only. Full suite: 85 tests.
  Interview explanation: "I froze the classifiers, kept fresh examples out of
  tuning, and found that the early model improvements did not hold up against
  matching baselines. That tells me which claims are supported before I invest
  in stronger training." One encoder seed per mask and the shared validation
  partition remain limitations; no official test or paid compute was used.

- Added the no-refit confirmation CLI with dataset and selection verification,
  exact original/fresh artifact loading and atomic aggregate reports. A synthetic
  end-to-end check proves no image sampling/refitting or source mutation and
  preserves an earlier report when its input protocol is altered. CLI help
  checked. The October 12 fixed confirmation protocol is declared before scores.

- Added fixed saved-classifier confirmation scoring for AdamW and ridge.
  Original scores/state must reproduce before fresh rows are evaluated; exact
  feature provenance and no overlap with prior tuning/training rows are required.
  Two synthetic tests verify unchanged normalization/state/source bytes/RNG and
  rejection of altered representations, dimensions, indices and protocol.
  Content fingerprints also reject features/labels mutated after verification.

- Added confirmation selection CLI and validation-only feature extraction.
  Verified artifacts retain their confirmation status; matched fitting and
  saved-classifier persistence reject these rows to prevent retuning.
  Two synthetic workflow tests passed, including unchanged old output after
  invalid CLI input and legacy pilot compatibility checked by the full suite.

- Added reproducible confirmation selection: preserve the fitted pilot's exact
  training rows, exclude every validation row used by declared earlier pilots,
  and select balanced fresh rows only inside the fixed validation partition.
  Embedded source documents are revalidated, including after rehashed edits;
  nested/duplicate exclusions and insufficient class coverage are rejected.
  Three synthetic tests passed; no new real-data score has been observed.

## October 11, 2026

- Added fixed mean/max/mean-plus-population-std pooling to the frozen image API.
  Three synthetic tests check analytic moments, batch isolation, constant
  tokens, invalid inputs, no gradients/mutations, and preserved encoder state.
  The doubled mean_std feature width is explicit; no quality result is claimed.

- Integrated pooling into feature artifacts, verification and the matched
  comparison CLI. Old mean artifacts remain valid. Two synthetic pipeline
  tests cover all three contracts, mislabelled dimensions, matched random
  features, and wrong-directory reuse rejected before fitting.

- Added a controlled fixed-checkpoint pooling comparison API with matched
  random pooling and shared pixel classifiers. Three synthetic checks reject
  changed checkpoint/seed/examples, reproduce saved scores and paired errors,
  and prove one pixel fit per classifier seed (ridge once overall).

- Added the verified saved-feature pooling CLI, with duplicate-arm rejection,
  atomic reports and optional selected-classifier persistence. An end-to-end
  synthetic workflow confirms zero image reads, unchanged source artifacts,
  matched dimensions, and edited labels rejected before any fitting. CLI help checked.

- Added provenance-verified feature geometry inspection: numerical/effective
  rank, spatial-feature variance, row norms and mean pair cosine. Three
  synthetic checks cover analytic spectra, constant/zero rows, invariance,
  RNG/gradient isolation and a saved-artifact workflow with no image reads.
  Diagnostics are descriptive and never presented as classification quality.

- Added configurable target rectangles/context fractions to resumable RGB
  training, with explicit custom-mask checkpoint identity and patch counts.
  Three synthetic checks cover custom split-versus-continuous runs, changed
  masks rejected before sampling/replacement, malformed mask metadata and
  legacy default-checkpoint compatibility. Boolean geometry is rejected.

- Declared the fixed 500/200 pooling and 223-step target-mask experiment before
  observing its scores. Added a bounded two-phase driver that verifies source
  fingerprints, selected classifiers/paired errors, and actual historical
  image-order equality. Mean_std capacity and mask-token/compute confounding
  are explicit. Driver compilation/help checked before execution.

- Executed phase A on the declared checkpoint/500+200 examples. Learned
  mean/max/mean_std AdamW means: 26.67%/26.67%/28.67%; matching random:
  25.17%/27.33%/33.83%; pixels 28.00%. Ridge learned: 27%/24%/29.5%, random:
  24.5%/24.5%/30%, pixels 30%. Reproduced all 28 saved states and paired
  errors. Published aggregate metrics/provenance/geometry only. Full suite:
  77 tests. Spatial variance helped but does not demonstrate training benefit;
  reused validation and doubled mean_std classifier capacity are explicit.

- Executed phase B's 223-step 4x4-target run with identical initialization
  seed/optimizer/actual image order to the original 2x2 logs. AdamW learned
  validation mean 27.50% versus default 26.67%, random 25.17%, pixels 28.00%;
  ridge 27.5% versus default 27%, random 24.5%, pixels 30%. All 12 selected
  states and paired errors reproduce. Published aggregate results only;
  token counts/compute, one encoder seed and reused validation are explicit.
  Bound the cached training log to exact checkpoint bytes; a simulated
  mismatch preserved old output, and a retry with training disabled produced
  a byte-identical summary. Interview explanation: "I held initialization and
  image order fixed while changing mask coverage, reproduced every selected
  state, and reported a small pilot gain with its compute/data limitations."

## October 7, 2026

- Added a matched comparison CLI that extracts/reuses six balanced feature artifacts, copies checkpoint architecture for the random baseline, validates all data/provenance/configuration before fitting, shares probe grid/budget/seed, records all candidates/class outcomes/source hashes, and writes reports atomically. Published protocol, results and failure analysis in experiments/PILOT-2026-10-07.md.
- Final verification: all 43 tests passed locally. New end-to-end tests cover fixture extraction/verification/comparison, reuse without image reads, fairness failures before fitting, and report-write rollback. Real local CPU pilot: 100 training/50 validation examples, 23-step checkpoint, eight shared 200-step probe candidates; selected validation accuracy checkpoint 24% (12/50), random 30% (15/50), pixels 28% (14/50). No test features or scores, paid API/cloud, private/research data, or public weight/image artifacts.
- An initial LR 0.01/0.05, decay 0.01 grid exposed pixel overfitting (100% train, 20% validation, cross-entropy 102.4547); expanded the same grid for all representations. Scores are exploratory validation selection, not independent confirmation. The checkpoint has not demonstrated an advantage. Manifest is unchanged; selection hash cddc893ced41a1a7421977f78f929eec98e04f0bfa0ce39e29da5cf4902ab85b.
- Interview explanation: "I separated frozen representation evaluation from encoder training, matched the examples and architecture across baselines, and found that the early checkpoint still trails a random encoder on the exploratory pilot."
- Still pending: larger fixed pilots, stronger regularized baselines, multiple seeds, sustained JEPA training, pretrained comparison, probe-state persistence, and final official test evaluation.

- Implemented detached, bounded full-batch AdamW linear probes with training-only mean/std, near-constant-column handling, repeatable seeded initialization, weight-only decay, and preserved caller RNG. Added validation-only setting selection with fixed seed/budget, accuracy/cross-entropy, per-class counts and confusion matrices.
- Verification for this step: four new synthetic tests passed: ten-class separable features classify correctly, repeated fits match, changing validation values leaves fitted normalization/weights unchanged, source gradients/values are untouched, and malformed inputs or unequal candidate budgets fail.

- Added a reusable feature-artifact verifier and metadata-only inspection CLI. It checks exact balanced selection/namespace/labels, finite frozen float32 rows, recorded content hashes, normalization/pooling/architecture, checkpoint/random provenance, and runtime; test artifacts are excluded. File hashes bind reports to the actual loaded bytes without claiming producer authenticity.
- Verification for this step: three new tests passed for round-trip rows/file identity, array-copy isolation, wrong labels/indices/splits, edited features, incompatible metadata/runtime, and corrupted file rejection.

- Added a manifest-bound balanced pilot selector: deterministic per-class ordering within fixed train/validation partitions, exact indices, per-class counts and a fingerprint. Integrated full-selected-subset extraction; combining a pilot with test or a truncating limit is rejected before sampling.
- Verification for this step: three new synthetic tests passed for balance/disjointness/reproducibility/RNG isolation, malformed or edited selections, and exact extraction/no-test boundaries. Created the real local 100-train/50-validation selection after rebuilding the dataset manifest; image/model artifacts remain ignored.
- Interview explanation: "I fixed the same balanced examples for every representation, so a pilot comparison cannot silently change class mix or cross a data split."

## October 5, 2026

- Implemented frozen context/target full-image embeddings: fixed RGB patches, all 64 positions, mean pooling, inference without gradients, and restoration of caller model mode. Added seeded random-encoder and normalized NCHW raw-pixel feature baselines.
- Added bounded extraction from fixed train/validation/test namespaces and atomic local feature artifacts containing labels, exact indices, manifest identity, configuration/scaling/pooling, extraction settings, and feature hashes. Checkpoint provenance hashes the exact bytes loaded; invalid data/checkpoint identity is rejected before sampling. Random model construction preserves caller CPU RNG.
- Verification: 30 unit tests passed, covering pooling against direct full-position encoding, unchanged weights/gradients, restored modes on failure, seeded baselines/RNG isolation, exact example/label/namespace identity, repeatable artifacts, mismatched data/checkpoints, invalid bounds, and non-finite encoders.
- Real CIFAR-10 check: extracted the same 64 training examples using the 23-step checkpoint (32 dimensions), a matching random encoder (32), and raw pixels (3,072), plus 64 validation examples from the checkpoint via the CLI. All features were finite. Manifest hash remains `0333e4c2400a89a694e5b2f3b51ff39482e3cdf9397c5e6969fc9995ad1cec44`. Artifacts/metrics remain local and ignored; no paid compute or research data was used.
- Interview explanation: "I separated representation learning from evaluation and made checkpoint, random-encoder, and pixel features traceable to the same examples, so the next probe compares representations fairly."
- Still pending: linear probes, balanced pilot/full-split extraction, validation-only model selection, sustained training, pretrained comparisons, and any classification-quality result. The first-index feature checks are execution checks, not class-balanced benchmarks or measured representation quality.

## October 4, 2026

- Added bounded, resumable CIFAR-10 CPU training with manifest/model/settings/runtime identity checks. Checkpoints preserve the model, optimizer, global step, sampling RNG, and PyTorch RNG; deterministic mask seeds continue from the restored step. Labels are never used in the JEPA objective and only the fixed training partition is sampled.
- Added atomic checkpoint replacement and clear additional-step semantics, gradient norms, and loss/embedding diagnostics. Failed saves preserve the previous checkpoint. Saving is at invocation boundaries; interrupted unsaved steps are not recovered.
- Verification: 23 unit tests passed. Split-versus-continuous training matched diagnostics, all model/optimizer tensors, and both RNG states exactly in the same CPU environment. Mismatched splits, settings, model, runtime, missing state, and edited manifests were rejected before image sampling; a simulated disk error preserved the old checkpoint and cleaned its temporary file.
- Ran a real-image CPU pilot for 20 steps (batch four), then resumed the checkpoint for three additional steps. All losses/gradient norms were finite. Manifest hash remains `0333e4c2400a89a694e5b2f3b51ff39482e3cdf9397c5e6969fc9995ad1cec44`. Data, model artifacts, and metrics stay in ignored local directories; no paid API/cloud compute was used.
- Interview explanation: "I made real-data JEPA runs reproducibly resumable and tied each checkpoint to the exact data split, so an experiment cannot silently resume against different examples or training settings."
- Still pending: frozen full-image embeddings, probes, sustained training, and raw-pixel/random-encoder/pretrained comparisons. The pilot verifies training and recovery, not downstream accuracy or useful representations.

## October 3, 2026

- Selected official CIFAR-10 RGB images and frozen-embedding ten-class classification as the first public experiment. Downloaded the binary archive locally and verified its published MD5 before extracting the six expected files into ignored `data/`.
- Added binary record loading without pickle, content fingerprints, channel-preserving RGB patch preparation, and stable stratified splits: 45,000 train, 5,000 validation, 10,000 official test. The manifest hash is `0333e4c2400a89a694e5b2f3b51ff39482e3cdf9397c5e6969fc9995ad1cec44`.
- Added a bounded public-data smoke runner that revalidates the data/split manifest, samples only training images, and uses the existing JEPA loss, frozen EMA target, and diagnostics. Class labels are not used in its training objective.
- Verification: 18 unit tests passed, covering RGB channel/patch order and model gradients, corrupt binary records, stable/disjoint class-balanced splits, protocol fingerprints, and reproducible training-only smoke sampling. Ran three real-image CPU steps (batch four) with finite loss/gradients. A changed manifest is rejected before sampling. Data, images, weights, and run metrics remain ignored; the public protocol records metadata only.
- Interview explanation: "I connected the model to a real RGB dataset and locked down provenance and evaluation splits before fitting a probe, so later embedding comparisons use the same examples without leaking validation or test images into training."
- Still pending: sustained/resumable public-data training, frozen embedding extraction, linear probes, pretrained/raw-pixel/random-encoder comparison results, and any useful-embedding quality claim. Three smoke steps establish wiring only.

## October 2, 2026

- Implemented compact Transformer context/target encoders, positional embeddings, and a masked-target predictor. The teacher is frozen and evaluated without gradients; an EMA update moves it toward the context encoder.
- Context encoding gathers raw visible patches before attention. Per-example masks are checked for bounds, uniqueness, and target/context overlap.
- Added bounded synthetic CPU training, loss and embedding standard-deviation/covariance diagnostics, and resumable model/optimizer/configuration/RNG checkpoints. Added a pinned optional PyTorch training dependency and CPU training checks to CI.
- Verification: 11 tests passed, including gradient boundaries, prediction invariance to hidden-pixel changes, exact EMA interpolation/endpoints, mask validation, seeded training, and split-versus-continuous checkpoint resume. Ran 20 synthetic steps and resumed for three more steps successfully; these are execution checks, not a public-data quality result.
- Interview explanation: "I built masked embedding prediction with a frozen EMA teacher, verified hidden pixels cannot reach the context encoder, and made the training state reproducibly resumable."
- Still pending: dataset/task selection, data splits, real-data training, pretrained comparison, downstream probes, and useful-embedding results. Checkpoints and metrics remain in ignored local directories.

## September 29, 2026

- Started the image experiment foundation with non-overlapping patch extraction and position metadata.
- Added deterministic target-block masks, visible context sampling, and a synthetic CLI inspection demo.
- Added tests for target/context separation, complete grid coverage, input validation, pixel preservation, and seed isolation.
- Model training and custom learned embeddings remain future work, beginning October 1.
- Verification: six unit tests passed; the seeded CLI demo generated 64 patches, 45 context patches, and four target patches. Added GitHub Actions checks for Python 3.11 and 3.13.

## October 9, 2026

- Added atomic fitted-linear-probe persistence, tied to the exact verified training/validation feature artifacts. Loading validates state/configuration/runtime/fingerprints and reproduces recorded scores; it never refits or evaluates test. Round-trip checks cover restored scores/weights, caller RNG, tensor copy isolation, altered inputs/state/schema/runtime, corrupt files, and failed-save rollback. Runner integration remains next.

- Integrated selected-probe persistence into the matched comparison API/CLI. Reports record content-addressed classifier files and source/state hashes. Existing identical states are verified/reused; earlier classifiers survive subsequent runs. Synthetic checks reproduce each saved score and verify an identical rerun retains the same bytes/paths.

- Added a saved-probe scoring API/CLI that revalidates data, selection, feature artifacts and classifier identity, then reproduces scores without refitting or sampling raw images. A complete synthetic pipeline test checks identical recorded validation outcomes, no image reads/refitting, and rejection of edited labels before scoring.

- Added a training-only normalized multiclass ridge baseline with unpenalized intercept, bounded alpha selection, and smaller primal/dual float64 solves. Fitted ridge classifiers can use the same atomic artifact/recheck path. Synthetic tests check shrinkage, caller RNG/gradient isolation, validation independence, primal/dual equivalence, selection metrics, invalid settings, and artifact score round trips.

- Added matched multi-seed classifier comparison and optional ridge selection to the CLI. All seeds share fixed features and candidate budgets; ridge is deterministic and fitted once per representation. Reports retain every seed, mean/sample standard deviation, ridge metrics and saved states. Synthetic tests verify fairness, score restoration, caller RNG isolation, aggregate calculations and invalid-grid rejection before fitting. Declared the fixed 500/200, 223-step October 9 protocol before observing results.

- Executed the predeclared 500-training/200-validation pilot after committing its protocol. Resumed 23 to 223 JEPA steps; training-only sampling and finite diagnostics verified. Three AdamW classifier seeds measured means 24.83% checkpoint, 24.00% random, 28.00% pixels; matched ridge scored 27.0%, 24.5%, 30.0%. All twelve selected saved classifiers reproduced their scores; standalone no-refit CLI check passed. Published aggregate metrics/configuration/fingerprints, with no images/features/weights. All 54 local tests pass. Pixel baselines remain ahead; classifier-seed variation is not encoder-training uncertainty, and no official test score or learned-quality advantage is claimed.
- Interview explanation: "I compared learned, random and pixel features on the same examples, tested both AdamW and ridge heads, and made every selected classifier's score reproducible from its saved state. The pixel baseline still wins this pilot, guiding the next model/training experiment."

## October 10 — paired error diagnostics

Added bounded, descriptive paired classification counts: recovered/regressed predictions, per-class changes, confusion deltas and prediction histograms. Synthetic checks cover opposing changes, absent classes, identity, and invalid vectors; 2 focused tests passed. These do not imply statistical significance.

Integrated paired errors into matched comparisons for both classifier families using their selected predictions. Extracted one-representation fitting for later shared-baseline evaluation. Six comparison tests passed, including a deliberately permuted baseline and an exact three-fit assertion.

Added a saved-probe pair audit CLI with exact source alignment and score/state reproduction. A synthetic test covers both AdamW/ridge and rejects mismatched sources before scoring. A local real-data audit of the October 9 seed-29 checkpoint versus pixels reproduced 30 recoveries and 36 regressions on 200 validation examples (−3 percentage points), without refitting. Raw artifacts remain ignored. CLI help checked.

Added a controlled checkpoint-age input contract: 2–4 ordered ages, distinct checkpoint fingerprints, identical training/model/pooling settings and ordered examples, and exact shared random/pixel artifacts. A synthetic test rejects equal ages, duplicate weights, changed seeds/pooling/examples, and altered baseline fingerprints or values. Matching metadata does not itself prove checkpoint ancestry.

Implemented checkpoint-age evaluation with shared fitted baselines, repeated classifier seeds, deterministic ridge and paired errors against the earliest age and both baselines. Three progression tests passed; exact call counts prove shared-baseline reuse, saved classifiers persist, RNG is preserved, and a synthetic later-age regression is detected. Reserved baseline names are rejected.

Added the saved-feature progression CLI, dataset/selection verification and a synthetic end-to-end check proving zero image reads and unchanged source bytes. Declared the October 10 age comparison and two additional 223-step training seeds before running new scores; known October 9 validation results and reused tuning are disclosed. Full suite: 62 tests passed; CLI help checked.

Executed controlled 23/223-step comparison on 500/200 examples with the prospectively declared eight-setting grid. AdamW means 25.67%/26.67%, random 25.17%, pixels 28%; ridge 26%/27%, random 24.5%, pixels 30%. Sixteen saved classifiers and all paired errors reproduced. Published source/metric aggregates only. Corrected an erroneous historical grid reference in the new protocol: October 9 used four settings; the new eight settings were fixed before this run and did not change. Independent encoder-seed comparison B remains next.

Completed declared encoder-seed comparison: trained seeds 20261010/20261011 from scratch for 223 steps each, evaluated matching random seeds 31/37 with identical 500/200 examples and eight-setting classifier grids, and combined with the original training seed under the same grid. Learned/random/pixel AdamW means: 27.11%/25.67%/28.00%; ridge: 25.67%/25.33%/30%. Published all seed outcomes, diagnostics, paired errors and provenance. The experiment-specific summarizer reproduced 36 saved classifiers without refitting and verified pixel equality/training-partition-only sampling. Fixed its initial assumption that per-run reports contain a seed field by deriving seeds from the parent report. Full suite: 62 tests; synthetic 3-step training and masking smoke checks passed. No official test evaluation or paid compute.
