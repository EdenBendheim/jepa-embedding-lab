# Patch color and texture controls for frozen encoder readouts

Adding patch color and texture distributions raised accuracy from
30.00% to 31.40% on the original fitting folds. Both trained encoder
additions reduced accuracy from that stronger control, even though
their matching random additions scored lower. The pooled-edge head
still led on the original images at 32.40%.

## Accuracy on the same fitting folds

We reused the same 500 CIFAR-10 fitting images, five folds, and ridge
penalty as December 15. The shuffled column uses original-view heads
and shows the range across three shuffles of the same images. Each
encoder row averages three training or initialization seeds.
[Declared protocol](MULTIBLOCK-PATCH-DISTRIBUTIONS-2026-12-16-PROTOCOL.md)

| Readout | Original | Shuffled with original head |
| --- | ---: | ---: |
| RGB plus pooled edges | 32.40% | 25.60–27.60% |
| RGB plus within-patch edges | 30.00% | 30.00% |
| Within-patch baseline plus patch color | 29.60% | 29.60% |
| Within-patch baseline plus patch texture | 28.80% | 28.80% |
| Within-patch baseline plus both distributions | 31.40% | 31.40% |
| Both distributions plus prediction-only encoder | 29.60% | 29.60–29.87% |
| Both distributions plus position-margin encoder | 29.67% | 29.93–30.00% |
| Both distributions plus matched random encoder | 28.87% | 28.67–29.07% |

The combined distributions recovered 29 errors and regressed on 22
original images relative to the within-patch baseline. Both feature
groups scored lower when added separately. The combined head kept
the same predictions under each shuffle because its input tensor
was identical.

On the original images, each trained addition's incremental gain
fell by 3.00 percentage points from December 15. The prediction-only
gain went from +1.20 to −1.80 points. The position-margin gain went
from +1.27 to −1.73. In both trained arms, every seed scored below the
combined low-level control across all four views. Comparing with a
same-seed random addition alone would miss that loss.

The experiment measures the readouts on the fitting images. Adding
features changes the ridge design matrix and can change how the
classifier uses existing features. These comparisons leave open
whether the new controls capture the same information as the trained
encoders and how the results generalize.

## Replay the results

Keep the December 11 edge cache, December 13 patch-edge bundle and
December 15 encoder-transfer bundle. The first command indexes the
existing fitting rows and verifies exact invariance for all three
shuffles before saving the new patch statistics. The second and third
commands fit 15 low-level heads and 45 encoder-addition heads. The
last command verifies those and the 40 predecessor control heads
without reading images, running inference, or fitting. The recorded
run used Python 3.12.14 and PyTorch 2.8.0 on the CPU.

```sh
PYTHONPATH=src .venv/bin/python -m experiments.multiblock_patch_distribution_panel
PYTHONPATH=src .venv/bin/python -m experiments.run_multiblock_patch_controls_20261216
PYTHONPATH=src .venv/bin/python -m experiments.run_multiblock_patch_distribution_additions_20261216
PYTHONPATH=src .venv/bin/python -m experiments.run_multiblock_patch_distribution_additions_20261216 --replay
```

The new local artifacts live under `runs/multiblock-patch-distributions-20261216`.
The December 12 exposure bundle remains the source for future validation
reservations. [December 12 validation](MULTIBLOCK-EDGE-CONFIRMATION-2026-12-12.md)
