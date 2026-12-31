# Does the predictor use layout when brightness is matched?

The trained predictor scored **0.27750** with the original stripe
layout and **0.28024** with its paired layout. The mean increase was
**0.00274**. The brightness-plus-position baseline still scored lower
at **0.26714**, and the minimum loss for sharing a prediction across
each pair was **0.24889**.

## Fixed comparison

Each of the 48 scoring pairs contains two arrangements of the same
eight visible patch vectors. Both arrangements follow the generator.
They use the same left-half mask and have different right-half target
patches. For the swap, the predictor gets the other arrangement while
the reference stays the initial teacher’s output on the original
full image. All three teachers distinguished the two arrangements
on all 48 pairs. The teacher sees the whole image, including the
visible half, so this is an embedding prediction comparison.

| Updates | Aligned | Swapped | Swap minus aligned | Brightness and position | Shared prediction minimum |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.51118 | 0.51122 | 0.000038 | 0.26714 | 0.24889 |
| 96 | 0.27750 | 0.28024 | 0.002739 | 0.26714 | 0.24889 |

At 96 updates, the original layout beat the paired layout on
48, 47, and 48 of 48 pairs for seeds 29, 31, and 37. The respective
mean gaps were 0.00564, 0.00178, and 0.00079. These are repeated
measurements on the same 48 pairs. The gain shows sensitivity to
patch placement under this intervention. Every trained seed still
trailed the brightness baseline and the shared prediction minimum
on mean loss.

The brightness readout uses 128 separate calibration pairs. The
shared-prediction minimum uses the scoring targets to give the best
possible loss when two layouts must produce identical predictions.
It is a diagnostic bound. Training uses an EMA teacher and
scoring uses the fixed initial teacher. The experiment uses one
mask, three seeds, and a fixed synthetic continuation rule.
Generalization to new mask geometries or real images remains open.
[Declared protocol](PAIRED-LAYOUT-2026-12-30-PROTOCOL.md)

## Reproduce

From the repository root with the training extra installed:

```sh
PYTHONPATH=src .venv/bin/python -m experiments.run_paired_layout_20261230
PYTHONPATH=src .venv/bin/python -m experiments.run_paired_layout_20261230 --verify
```

Both commands train on one CPU thread with generated inputs.
The first writes aggregate losses, pair counts, and source
fingerprints to `runs/paired-layout-20261230/report.json`. The
second reproduces and compares the full report. The December 22
and December 28 synthetic reports also reproduced byte for byte.
The December 12 frozen replay verified 21 classifiers without
refitting or running the encoders.
