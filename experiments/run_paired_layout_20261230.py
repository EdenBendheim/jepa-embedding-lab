"""Score layout conditioning with matched pairs and a frozen teacher."""

import argparse
import json
from pathlib import Path
import platform
from statistics import mean

import torch

from experiments.brightness_teacher_baseline import fit_brightness_only, predict_brightness_only
from experiments.context_swap_control import loss_by_image, paired_loss_summary
from experiments.immutable_report import publish_report
from experiments.paired_layout_data import VISIBLE, HIDDEN, stripe_pairs
from experiments.run_synthetic_context_controls_20261222 import SEEDS, teacher_all
from experiments.train_paired_layout import (
    CONFIG, EMA_MOMENTUM, GRADIENT_NORM, LEARNING_RATE, PAIRS_PER_BATCH,
    STEPS, TRAIN_SEED_OFFSET, train_paired_layout,
)
from jepa_lab.model import JEPA, config_dict
from jepa_lab.objective_run import file_sha


PANELS = {
    'calibration': dict(pairs=128, seed=3_030_029),
    'scoring': dict(pairs=48, seed=1_030_029),
}
SOURCES = (
    'experiments/PAIRED-LAYOUT-2026-12-30-PROTOCOL.md',
    'experiments/brightness_teacher_baseline.py',
    'experiments/context_swap_control.py',
    'experiments/immutable_report.py',
    'experiments/paired_layout_data.py',
    'experiments/run_paired_layout_20261230.py',
    'experiments/run_synthetic_context_controls_20261222.py',
    'experiments/train_paired_layout.py',
    'src/jepa_lab/model.py',
    'src/jepa_lab/positions.py',
)


def paired_panel(*, pairs, seed):
    return stripe_pairs(pairs, torch.Generator().manual_seed(seed))


def swap_visible_pair_members(images):
    swapped = images.clone()
    swapped[:, :, VISIBLE, :] = images.flip(1)[:, :, VISIBLE, :]
    return swapped


def matched_brightness(images):
    values = images[:, :, VISIBLE, :].double().flatten(2)
    return values.sort(dim=-1).values.mean(dim=-1).flatten()


def pair_losses(prediction, targets):
    return loss_by_image(prediction, targets).reshape(-1, 2).mean(dim=1)


def shared_prediction_floor(targets):
    """Minimum loss if both members must share one prediction per target and channel."""
    pairs = targets.unflatten(0, (-1, 2)).double()
    shared = pairs.mean(dim=1, keepdim=True).expand_as(pairs).flatten(0, 1)
    return pair_losses(shared, targets)


def evaluate_seed(seed, calibration, scoring, *, steps=STEPS):
    trained = train_paired_layout(seed, steps=steps)
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        torch.manual_seed(seed)
        initial = JEPA(CONFIG).eval()
        calibration_targets = teacher_all(initial, calibration.flatten(0, 1))[:, HIDDEN, :]
        scoring_images = scoring.flatten(0, 1)
        teacher_targets = teacher_all(initial, scoring_images)[:, HIDDEN, :]
        swapped = swap_visible_pair_members(scoring).flatten(0, 1)
        # The fixed hidden columns have 8 readout positions, numbered in HIDDEN order.
        slots = torch.arange(len(HIDDEN))
        readout = fit_brightness_only(matched_brightness(calibration), slots, calibration_targets,
                                     positions=len(HIDDEN))
        brightness = pair_losses(
            predict_brightness_only(readout, matched_brightness(scoring), slots), teacher_targets)
        floor = shared_prediction_floor(teacher_targets)
        teacher_pairs = teacher_targets.unflatten(0, (-1, 2))
        differing = (teacher_pairs[:, 0] != teacher_pairs[:, 1]).flatten(1).any(dim=1)
        stages = []
        for step, model in ((0, initial), (steps, trained)):
            aligned = pair_losses(model(scoring_images, VISIBLE, HIDDEN)[0], teacher_targets)
            swapped_losses = pair_losses(model(swapped, VISIBLE, HIDDEN)[0], teacher_targets)
            stages.append(dict(
                step=step, swap=paired_loss_summary(swapped_losses, aligned),
                brightness=paired_loss_summary(brightness, aligned),
                shared_floor=paired_loss_summary(floor, aligned),
            ))
    return dict(seed=seed, differing_teacher_pairs=int(differing.sum()), stages=stages)


def evaluate():
    calibration = paired_panel(**PANELS['calibration'])
    scoring = paired_panel(**PANELS['scoring'])
    rows = [evaluate_seed(seed, calibration, scoring) for seed in SEEDS]
    summary = []
    for stages in zip(*(row['stages'] for row in rows), strict=True):
        summary.append(dict(
            step=stages[0]['step'],
            **{name: {field: mean(stage[name][field] for stage in stages)
                      for field in ('baseline_mean', 'candidate_mean', 'mean_reduction')}
               for name in ('swap', 'brightness', 'shared_floor')},
        ))
    root = Path(__file__).resolve().parents[1]
    return dict(
        scope='Generated stripe pairs with a fixed mask. No public dataset access.',
        config=config_dict(CONFIG), seeds=list(SEEDS), panels=PANELS,
        visible=list(VISIBLE), hidden=list(HIDDEN),
        training=dict(steps=STEPS, pairs_per_batch=PAIRS_PER_BATCH, data_seed_offset=TRAIN_SEED_OFFSET,
                      learning_rate=LEARNING_RATE, momentum=EMA_MOMENTUM, gradient_norm=GRADIENT_NORM),
        rows=rows, mean_across_seeds=summary,
        source_sha256={name: file_sha(root / name) for name in SOURCES},
        runtime=dict(python=platform.python_version(), torch=str(torch.__version__),
                     cpu_threads=torch.get_num_threads()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('runs/paired-layout-20261230/report.json'))
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    try:
        report = evaluate()
        publish_report(args.output, report, verify=args.verify)
    except (ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))
    print(json.dumps(report['mean_across_seeds'], indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
