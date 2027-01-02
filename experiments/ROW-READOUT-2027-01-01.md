# A calibrated row correction transfers to an unseen synthetic mask

On a checkerboard context mask, adding one visible-row feature reduced
frozen JEPA prediction loss from **0.29419 to 0.06765**. Applying the same
calibration method to the brightness-plus-position baseline reached
**0.04916**. The frozen encoder added no advantage over that corrected
baseline on these stripe pairs.

| Scoring mask | Brightness and position | Add row correction | Frozen JEPA | Add row correction | Shared-prediction minimum |
| --- | ---: | ---: | ---: | ---: | ---: |
| Left half | 0.28090 | 0.04933 | 0.28837 | 0.06259 | 0.26367 |
| Checkerboard | 0.28075 | 0.04916 | 0.29419 | 0.06765 | 0.26358 |

The checkerboard uses two visible patches per row. Calibration used left
and right halves only, which together covered every target coordinate.
All scoring images come from 48 new synthetic pairs. Each pair has the
same visible patch values arranged in two layouts. For each target the
correction uses the mean intensity of visible patches in its row,
centered by the whole visible mean. We fit one slope per coordinate and
channel to paired calibration residuals, then apply it one image at a
time. The fit uses squared error. The table reports mean Smooth L1 against
the frozen initial teacher over the same pairs at three seeds.

The JEPA correction improved all 48 checkerboard pairs at each seed.
Mean improvements were 0.20889, 0.25159, and 0.21913. Giving the corrected
JEPA the other visible layout while holding its target fixed raised the
checkerboard loss to 0.75615. The brightness-plus-position predictions
were identical on the two layouts. The shared-prediction minimum is a
diagnostic that uses scoring labels. It constrains a predictor that
returns the same output for both layouts.

The correction uses a row continuation rule built into these generated
images. It transfers to another mask within that rule, and transfer to
different image structure or CIFAR-10 remains open. The checkpoint
recipe was reproduced from December 30. The core model and its training
objective were preserved. [Declared protocol](ROW-READOUT-2027-01-01-PROTOCOL.md)

## Reproduce

From the repository root with the training extra installed:

```sh
PYTHONPATH=src .venv/bin/python -m experiments.run_row_readout_20270101
PYTHONPATH=src .venv/bin/python -m experiments.run_row_readout_20270101 --verify
```

Both commands use one CPU thread. The first writes aggregate losses,
paired counts, and source fingerprints to
`runs/row-readout-20270101/report.json`. Verification reruns the comparison
and checks report equality. The December 28 and December 30 synthetic
reports also reproduced, and the December 12 CIFAR-10 replay verified
all 21 frozen classifiers without fitting or encoder calls.
