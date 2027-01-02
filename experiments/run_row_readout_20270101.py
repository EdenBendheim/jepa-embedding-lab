"""Compare calibrated row readouts on fresh stripe pairs and an unseen mask."""

import argparse
import json
from pathlib import Path
import platform
from statistics import mean

import torch

from experiments.brightness_teacher_baseline import predict_brightness_only
from experiments.context_swap_control import paired_loss_summary
from experiments.immutable_report import publish_report
from experiments.paired_row_ridge import ROW_PENALTY, apply_row_ridge
from experiments.row_readout_calibration import (
    CALIBRATION_MASKS, CHECKERBOARD, CHECKERBOARD_TARGET, fit_row_readouts, frozen_view,
)
from experiments.run_paired_layout_20261230 import pair_losses, paired_panel, shared_prediction_floor
from experiments.run_synthetic_context_controls_20261222 import SEEDS, teacher_all
from experiments.train_paired_layout import CONFIG, STEPS, train_paired_layout
from jepa_lab.model import JEPA, config_dict
from jepa_lab.objective_run import file_sha


PANEL_SETTINGS = {
    'calibration': dict(pairs=128, seed=3_101_029),
    'scoring': dict(pairs=48, seed=1_101_029),
}
SCORE_MASKS = {'left_half': CALIBRATION_MASKS[0], 'checkerboard': (CHECKERBOARD, CHECKERBOARD_TARGET)}
SOURCE_FILES = (
    'experiments/ROW-READOUT-2027-01-01-PROTOCOL.md',
    'experiments/brightness_teacher_baseline.py',
    'experiments/context_swap_control.py',
    'experiments/immutable_report.py',
    'experiments/paired_layout_data.py',
    'experiments/paired_row_ridge.py',
    'experiments/row_context_features.py',
    'experiments/row_readout_calibration.py',
    'experiments/run_paired_layout_20261230.py',
    'experiments/run_row_readout_20270101.py',
    'experiments/run_synthetic_context_controls_20261222.py',
    'experiments/train_paired_layout.py',
    'src/jepa_lab/model.py',
    'src/jepa_lab/positions.py',
)


def score_view(view, readouts):
    brightness = predict_brightness_only(readouts.brightness, view.brightness, view.indices)
    return {name: pair_losses(output, view.teacher) for name, output in (
        ('brightness', brightness),
        ('brightness_row', apply_row_ridge(readouts.brightness_row, view.row_features, view.indices, brightness)),
        ('jepa', view.prediction),
        ('jepa_row', apply_row_ridge(readouts.jepa_row, view.row_features, view.indices, view.prediction)),
    )}


def evaluate_mask(trained, scoring, reference, readouts, context, target):
    images = scoring.flatten(0, 1)
    swapped = scoring.clone()
    swapped[:, :, context, :] = scoring.flip(1)[:, :, context, :]
    matched_view = frozen_view(trained, images, reference, context, target)
    swapped_view = frozen_view(trained, swapped.flatten(0, 1), reference, context, target)
    matched = score_view(matched_view, readouts)
    other = score_view(swapped_view, readouts)
    floor = shared_prediction_floor(matched_view.teacher)
    return dict(
        comparisons={
            'jepa_correction': paired_loss_summary(matched['jepa'], matched['jepa_row']),
            'brightness_correction': paired_loss_summary(matched['brightness'], matched['brightness_row']),
            'corrected_jepa_vs_corrected_brightness': paired_loss_summary(matched['brightness_row'], matched['jepa_row']),
            'corrected_jepa_vs_shared_floor': paired_loss_summary(floor, matched['jepa_row']),
        },
        swap={name: paired_loss_summary(other[name], loss) for name, loss in matched.items()},
    )


def evaluate_seed(seed, calibration, scoring, *, steps=STEPS):
    trained = train_paired_layout(seed, steps=steps)
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        torch.manual_seed(seed)
        initial = JEPA(CONFIG).eval()
        images = calibration.flatten(0, 1)
        fitting_targets = teacher_all(initial, images)
        readouts = fit_row_readouts([
            frozen_view(trained, images, fitting_targets, context, target)
            for context, target in CALIBRATION_MASKS
        ])
        reference = teacher_all(initial, scoring.flatten(0, 1))
        return dict(seed=seed, masks={
            name: evaluate_mask(trained, scoring, reference, readouts, *mask)
            for name, mask in SCORE_MASKS.items()
        })


def summarize(rows):
    return {
        mask: {
            category: {
                name: {key: mean(row['masks'][mask][category][name][key] for row in rows)
                       for key in ('baseline_mean', 'candidate_mean', 'mean_reduction')}
                for name in comparisons
            } for category, comparisons in groups.items()
        } for mask, groups in rows[0]['masks'].items()
    }


def evaluate():
    rows = [evaluate_seed(seed, paired_panel(**PANEL_SETTINGS['calibration']),
                          paired_panel(**PANEL_SETTINGS['scoring'])) for seed in SEEDS]
    root = Path(__file__).resolve().parents[1]
    return dict(
        scope='Frozen prediction readouts on generated stripes. No public dataset access.',
        config=config_dict(CONFIG), seeds=list(SEEDS), training_steps=STEPS, panels=PANEL_SETTINGS,
        fitting_masks=CALIBRATION_MASKS, scoring_masks=SCORE_MASKS, ridge_penalty=ROW_PENALTY,
        primary=dict(mask='checkerboard', comparison='jepa_correction', field='mean_reduction'),
        rows=rows, mean_across_seeds=summarize(rows),
        source_sha256={name: file_sha(root / name) for name in SOURCE_FILES},
        runtime=dict(python=platform.python_version(), torch=str(torch.__version__),
                     cpu_threads=torch.get_num_threads()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('runs/row-readout-20270101/report.json'))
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
