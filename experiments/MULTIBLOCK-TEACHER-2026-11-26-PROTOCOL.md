# Teacher content and coordinate audit

The [November 25 pilot](MULTIBLOCK-POSITION-2026-11-25.md) found a small
quadrant accuracy gain after adding a margin between neighboring target
blocks. This audit asks whether the frozen predictors distinguish image
content and target coordinates. It uses the same six checkpoints and the
three seed-matched initial models.

Read the original 500 fitting images in saved selection order in batches of
20. Use four fixed shared masks, targeting every patch exactly once across
the masks. Each image/mask pair keeps its prediction fixed while the audit
changes the teacher target. Measure Smooth L1 for its original target, the
same offset in the next block, and a target from each of the 19 other images
in the batch at either block. On the original RGB patches, also shift the
teacher patch grid four columns with wrapping. Gather each patch at its new
coordinate to compare the same raw patch identity. The predictor still
receives the original context and mask.

The primary readouts are the same-image versus other-image error gap at
the matching block, and the same-image error change when coordinate labels
move. The cyclic block gap measures sensitivity to the reassignment used by
the training loss. Repeat the block and image controls with each image
flattened to its mean RGB and with all pixels set to the same neutral value.
Report crossed interactions and averages by mask, seed and training arm.
Use the original fitting selection and keep validation and test reserved.

Changing blocks alters both content and position. The coordinate shift fixes
raw patch identity and changes the positional labels that condition attention.
It is an artificial perturbation. Each arm has its own learned teacher.
Compare within-arm gaps and treat differences between arms as descriptive.
The 19 donors come from the fixed local batch. None of these gaps measures
classification accuracy or robustness on fresh images.

The [machine-readable protocol](multiblock-teacher-protocol-20261126.json)
pins the audit source, the earlier pilot and mask schedule before scoring.
Run from the repository root with the original pinned runtime and checkpoints.

```sh
PYTHONPATH=src .venv/bin/python -m experiments.run_multiblock_teacher_20261126 --preflight
PYTHONPATH=src .venv/bin/python -m experiments.run_multiblock_teacher_20261126
PYTHONPATH=src .venv/bin/python -m experiments.run_multiblock_teacher_20261126 --replay
```

Replay rereads the same fitting images and repeats inference. It requires
matching saved aggregate values. Checkpoints, images and fitting indices
stay local.
