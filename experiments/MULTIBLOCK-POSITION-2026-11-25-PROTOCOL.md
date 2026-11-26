# Target-block position margin protocol

The November 20 quadrant readout matched the random encoder and trailed
regional RGB. This pilot asks whether a training loss that distinguishes
target blocks improves frozen quadrant features.

Both arms use joint four-by-2×2 target prediction and the same 96 optimizer
updates, four images per step, width 32, and seeds 29, 31 and 37. Within a
seed, the arms share initialization, masks, actual image order, and predictor
token count. The variant adds 0.25 times a margin hinge to Smooth L1. At each
target token it compares the prediction’s distance to its matching teacher
token against the distance to the same offset in the next target block. The
last block wraps to the first. The margin is 0.10. Both teacher tokens come
from the same image and remain detached.

Freeze both encoders and their seed-matched random control. Fit ridge heads
with alpha 0.1 on five fixed stratified folds (seed 29) across the original 500
fitting rows. For each arm and random control, score global means and
ordered quadrant means. Use global and regional RGB moments as corresponding
baselines. The primary contrast is position margin minus prediction only for
quadrant accuracy. Random quadrants, regional RGB, global means, and paired
recovered/regressed counts are secondary comparisons.

Use only the fixed CIFAR-10 training partition. Keep the validation exposure
record and official test set reserved. Some scoring rows may overlap encoder
training. The results describe this fitting panel and these three seeds.
The auxiliary adds computation and can reward location cues. Any observed
gain needs a separately declared independent evaluation.

The [machine-readable protocol](multiblock-position-protocol-20261125.json)
pins code, driver, runtime, the manifest, the fitting panel and the prior
validation exposure record. Run from the repository root.

```sh
PYTHONPATH=src .venv/bin/python -m experiments.run_multiblock_position_20261125 --preflight
PYTHONPATH=src .venv/bin/python -m experiments.run_multiblock_position_20261125
PYTHONPATH=src .venv/bin/python -m experiments.run_multiblock_position_20261125 --replay
```

Replay reuses the encoder checkpoints and reads the same fitting images to
refit and score the fixed ridge heads. Store encoder checkpoints, per-step
records, image-order data and local output in the ignored run directory.
