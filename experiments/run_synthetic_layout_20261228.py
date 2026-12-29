"""Replay a fixed synthetic trajectory with matching, rotated, and donor context."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import platform
from statistics import mean

import torch

from experiments.affine_context_baseline import reconstruct_affine
from experiments.brightness_teacher_baseline import fit_brightness_only, predict_brightness_only, visible_brightness
from experiments.context_swap_control import loss_by_image, paired_loss_summary, swap_visible_context
from experiments.immutable_report import publish_report
from experiments.position_only_teacher_baseline import fit_position_only
from experiments.run_synthetic_context_controls_20261222 import CONFIG, SEEDS, teacher_all
from experiments.synthetic_training_trajectory import capture_trajectory
from experiments.visible_layout_control import rotate_visible_layout
from jepa_lab.masking import block_mask
from jepa_lab.model import JEPA, config_dict, gather
from jepa_lab.objective_run import file_sha
from jepa_lab.train import synthetic_batch


MILESTONES = (12, 48, 96)
LAYOUT_SHIFTS = (1, 4, 7)
DONOR_SHIFTS = (1, 13, 25)
PANEL_SETTINGS = {
    'scoring': dict(images=48, data_seed=1_028_029, first_mask_seed=2_028_029),
    'calibration': dict(images=128, data_seed=3_028_029, first_mask_seed=4_028_029),
}
SOURCE_FILES = (
    'experiments/SYNTHETIC-LAYOUT-2026-12-28-PROTOCOL.md',
    'experiments/affine_context_baseline.py',
    'experiments/brightness_teacher_baseline.py',
    'experiments/context_swap_control.py',
    'experiments/immutable_report.py',
    'experiments/position_only_teacher_baseline.py',
    'experiments/run_synthetic_context_controls_20261222.py',
    'experiments/run_synthetic_layout_20261228.py',
    'experiments/synthetic_training_trajectory.py',
    'experiments/visible_layout_control.py',
    'src/jepa_lab/masking.py', 'src/jepa_lab/model.py', 'src/jepa_lab/objective.py',
    'src/jepa_lab/positions.py', 'src/jepa_lab/train.py',
)


@dataclass(frozen=True)
class MaskedPanel:
    images: torch.Tensor
    context: torch.Tensor
    targets: torch.Tensor


def make_panel(*, images, data_seed, first_mask_seed):
    patches = synthetic_batch(CONFIG, images, torch.Generator().manual_seed(data_seed))
    masks = [block_mask(CONFIG.rows, CONFIG.cols, seed=first_mask_seed + row) for row in range(images)]
    return MaskedPanel(patches, torch.tensor([mask.context for mask in masks]),
                       torch.tensor([mask.target for mask in masks]))


def predictor_losses(model, panel, targets, views):
    predictions = [model(images, panel.context, panel.targets)[0] for images in views]
    return torch.stack([loss_by_image(prediction, targets) for prediction in predictions]).mean(0)


def control_losses(model, scoring, calibration, frozen_target):
    calibration_vectors = teacher_all(model, calibration.images)
    brightness_readout = fit_brightness_only(
        visible_brightness(calibration.images, calibration.context),
        calibration.targets, gather(calibration_vectors, calibration.targets),
        positions=CONFIG.rows * CONFIG.cols)
    brightness_predictions = predict_brightness_only(
        brightness_readout, visible_brightness(scoring.images, scoring.context), scoring.targets)
    affine_input = reconstruct_affine(scoring.images, scoring.context, CONFIG)
    return dict(
        position_only=loss_by_image(fit_position_only(calibration_vectors)[scoring.targets], frozen_target),
        brightness_only=loss_by_image(brightness_predictions, frozen_target),
        affine=loss_by_image(gather(teacher_all(model, affine_input), scoring.targets), frozen_target),
    )


def compare_seed(seed, scoring, calibration, *, milestones=MILESTONES):
    states = capture_trajectory(CONFIG, seed=seed, milestones=milestones)
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        torch.manual_seed(seed)
        model = JEPA(CONFIG).eval()
        frozen_target = gather(teacher_all(model, scoring.images), scoring.targets)
        controls = control_losses(model, scoring, calibration, frozen_target)
        rotated = [rotate_visible_layout(scoring.images, scoring.context, shift=shift) for shift in LAYOUT_SHIFTS]
        donors = [swap_visible_context(scoring.images, scoring.context, shift=shift) for shift in DONOR_SHIFTS]

        initial = predictor_losses(model, scoring, frozen_target, [scoring.images])
        timeline = []
        for step, state in zip((0, *milestones), (None, *states), strict=True):
            if state is not None:
                model.load_state_dict(state['model'])
            matching = initial if step == 0 else predictor_losses(model, scoring, frozen_target, [scoring.images])
            references = {
                'layout_rotation': predictor_losses(model, scoring, frozen_target, rotated),
                'other_image': predictor_losses(model, scoring, frozen_target, donors),
                'initial': initial,
                **controls,
            }
            timeline.append(dict(step=step, paired={key: paired_loss_summary(value, matching)
                                                     for key, value in references.items()}))
    return dict(seed=seed, trajectory=timeline)


def evaluate():
    scoring = make_panel(**PANEL_SETTINGS['scoring'])
    calibration = make_panel(**PANEL_SETTINGS['calibration'])
    rows = [compare_seed(seed, scoring, calibration) for seed in SEEDS]
    summary = []
    for stages in zip(*(row['trajectory'] for row in rows), strict=True):
        summary.append(dict(
            step=stages[0]['step'],
            paired={key: {field: mean(stage['paired'][key][field] for stage in stages)
                          for field in ('baseline_mean', 'candidate_mean', 'mean_reduction')}
                    for key in stages[0]['paired']},
        ))
    root = Path(__file__).resolve().parents[1]
    return dict(
        scope='Generated spatial patterns on shared panels. No public dataset access.',
        config=config_dict(CONFIG), seeds=list(SEEDS), panels=PANEL_SETTINGS,
        layout_shifts=list(LAYOUT_SHIFTS), donor_shifts=list(DONOR_SHIFTS),
        primary=dict(step=MILESTONES[-1], paired='layout_rotation', statistic='mean_reduction'),
        rows=rows, mean_across_seeds=summary,
        source_sha256={name: file_sha(root / name) for name in SOURCE_FILES},
        runtime=dict(python=platform.python_version(), torch=str(torch.__version__),
                     cpu_threads=torch.get_num_threads()),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, default=Path('runs/synthetic-layout-20261228/report.json'))
    cli.add_argument('--verify', action='store_true')
    args = cli.parse_args()
    torch.set_num_threads(1)
    try:
        report = evaluate()
        publish_report(args.output, report, verify=args.verify)
    except (ValueError, OSError, RuntimeError) as error:
        cli.error(str(error))
    print(json.dumps(report['mean_across_seeds'], indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
