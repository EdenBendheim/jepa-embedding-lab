# How much does visible patch placement matter after training?

After 96 updates, the trained predictor’s frozen-teacher loss was
**0.2669**. Using visible patches from other images raised it to
**0.3956**. Moving the same patches between visible positions raised
it to **0.26693**, a difference of **0.000024**. A calibrated
brightness-only readout scored **0.2293**.

## Results on the fixed scoring panel

Each row shows mean Smooth L1 across the same 48 scoring images
and three model seeds. Predictor checkpoints are stages of one
training trajectory per seed. Each seed’s frozen initial teacher
provides the same targets at every stage.

| Updates | Matching context | Within-image rotation | Other-image donors | Rotation minus matching |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.52663 | 0.52667 | 0.52473 | 0.000040 |
| 12 | 0.35687 | 0.35690 | 0.38579 | 0.000024 |
| 48 | 0.26893 | 0.26894 | 0.35097 | 0.000015 |
| 96 | 0.26691 | 0.26693 | 0.39555 | 0.000024 |

The correct arrangement beat the within-image rotation on 21, 23,
and 26 of 48 images at step 96 for seeds 29, 31, and 37. The mean
rotation gap was slightly negative for seed 31. The corresponding
counts against the donor intervention were 36, 34, and 32.

| Frozen control | Mean Smooth L1 |
| --- | ---: |
| Position-only calibration | 0.29787 |
| Position plus visible mean brightness | 0.22931 |
| Visible-only affine reconstruction encoded by the teacher | 0.00157 |

By step 48, matching loss was lower on average than the position-only
baseline. At step 96 it still trailed the brightness readout at every
seed. The donor gap grew with training, while the rotation gap stayed
close to zero. This shows a dependence on which image supplied the
visible values under these interventions. Rotation keeps the visible
values and their brightness distribution fixed, and the brightness
readout shows how far that simple statistic can go on this panel.
The affine control uses the generator’s spatial structure and teacher
weights.

The rotations can produce inputs outside the generated distribution,
and a shared scoring panel gives descriptive comparisons across model
seeds. This experiment leaves representation quality on real images
open. See the [declared setup](SYNTHETIC-LAYOUT-2026-12-28-PROTOCOL.md).

## Reproduce on CPU

From the repository root with the training extra installed:

```sh
PYTHONPATH=src .venv/bin/python -m experiments.run_synthetic_layout_20261228
PYTHONPATH=src .venv/bin/python -m experiments.run_synthetic_layout_20261228 --verify
```

Both commands use a single CPU thread and disposable checkpoints. The
first writes an aggregate report to `runs/synthetic-layout-20261228/report.json`.
The second compares the full report, including paired counts and source
fingerprints. The recorded run used Python 3.12.14 and PyTorch 2.8.0.
The December 22 synthetic report also reproduced byte for byte, and
the December 12 replay verified 21 frozen classifiers on 200 cached
validation rows with zero refits or encoder calls.
