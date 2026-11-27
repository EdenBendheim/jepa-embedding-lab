# Image matching and coordinate sensitivity in a frozen teacher

Both trained predictors match their own images much more closely than other
images at the same target positions. This gap grows when each image is
flattened to its average RGB. The margin model also shows a small increase in
coordinate sensitivity across all three seeds. The two signals differ by
several orders of magnitude on this fitting panel.

| Mean Smooth L1 difference | Prediction only | Position margin | Matched random |
| --- | ---: | ---: | ---: |
| Other image, same block | 0.28365 | 0.28085 | 0.00270 |
| Other image, same block after flattening to mean RGB | 0.39200 | 0.38995 | −0.00233 |
| Other image, same block with all inputs neutral | ≈0 | ≈0 | ≈0 |
| Same image, next block | 0.000721 | 0.000939 | 0.000030 |
| Same patch identity, moved teacher coordinates | 0.000048 | 0.000061 | 0.000032 |

Each number subtracts its corresponding same-image, matching-block error.
On original images the margin adds 0.000219 to the next-block gap and
0.000013 to the coordinate gap. The coordinate control moves each raw teacher
patch four columns with wrapping, then gathers its own token at the new
coordinate. The original masked prediction stays fixed. Neutral views leave
a small next-block gap and erase image matching.

The [protocol](MULTIBLOCK-TEACHER-2026-11-26-PROTOCOL.md) was committed at
`2bdd863` before scoring. The audit reopened six hash-verified checkpoints
and three matching initial models, kept the same masks and donor batches,
and covered all 64 target locations across four masks. A second pass
reproduced the complete local report. Each pass indexed exactly 500 fitting
images, with optimizer updates disabled. The validation exposure ledger kept
its hash and zero validation or test images were indexed.
[Arm, seed and mask aggregates](multiblock-teacher-results-20261126.json)

Mean RGB is sufficient for a large image-matching gap in this artificial
view. Flattening changes predictor inputs and teacher targets, so the
measurement cannot assign a fraction of the original gap to color. The
coordinate shift is also a controlled perturbation of both spatial cues and
attention. All gaps are descriptive, with separate teachers and the same
fitting rows across seeds. The audit leaves held-out embedding quality open.
