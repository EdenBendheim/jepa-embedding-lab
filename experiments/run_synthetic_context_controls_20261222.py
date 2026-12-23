"""Compare fixed-teacher synthetic predictions with visible-context controls."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import torch
from torch.nn.functional import layer_norm

from experiments.affine_context_baseline import reconstruct_affine
from experiments.context_swap_control import loss_by_image, paired_loss_summary, swap_visible_context
from experiments.immutable_report import publish_report
from experiments.position_only_teacher_baseline import fit_position_only
from jepa_lab.masking import block_mask
from jepa_lab.model import JEPA, ModelConfig, config_dict, gather
from jepa_lab.objective_run import file_sha
from jepa_lab.train import synthetic_batch, train_smoke


CONFIG = ModelConfig(rows=4, cols=4, embedding_dim=16, encoder_depth=1)
SEEDS = (29, 31, 37)
SHIFTS = (1, 9, 17)
STEPS = 12
SOURCE_FILES = (
    'experiments/SYNTHETIC-CONTEXT-CONTROLS-2026-12-22-PROTOCOL.md',
    'experiments/affine_context_baseline.py',
    'experiments/context_swap_control.py',
    'experiments/position_only_teacher_baseline.py',
    'experiments/run_synthetic_context_controls_20261222.py',
    'src/jepa_lab/masking.py', 'src/jepa_lab/model.py',
    'src/jepa_lab/objective.py', 'src/jepa_lab/train.py',
)


@dataclass(frozen=True)
class Panel:
    calibration: torch.Tensor
    images: torch.Tensor
    context: torch.Tensor
    targets: torch.Tensor


def make_panel():
    images = synthetic_batch(CONFIG, 32, torch.Generator().manual_seed(1_000_029))
    calibration = synthetic_batch(CONFIG, 64, torch.Generator().manual_seed(3_000_029))
    masks = [block_mask(CONFIG.rows, CONFIG.cols, seed=2_000_029 + row) for row in range(len(images))]
    return Panel(calibration, images, torch.tensor([mask.context for mask in masks]),
                 torch.tensor([mask.target for mask in masks]))


@torch.inference_mode()
def teacher_all(model, images):
    positions = torch.arange(images.shape[1]).expand(len(images), -1)
    return layer_norm(model.target_encoder(images, positions), (model.config.embedding_dim,))


@torch.inference_mode()
def predictor_losses(model, panel, frozen_target):
    correct_context = model(panel.images, panel.context, panel.targets)[0]
    correct = loss_by_image(correct_context, frozen_target)
    rotated = []
    for shift in SHIFTS:
        other_context = swap_visible_context(panel.images, panel.context, shift=shift)
        prediction = model(other_context, panel.context, panel.targets)[0]
        rotated.append(loss_by_image(prediction, frozen_target))
    return correct, rotated


def compare_seed(seed, panel, *, steps=STEPS):
    with TemporaryDirectory() as directory, torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = JEPA(CONFIG).eval()
        frozen_target = gather(teacher_all(model, panel.images), panel.targets)
        fixed_position = fit_position_only(teacher_all(model, panel.calibration))[panel.targets]
        reconstructed = reconstruct_affine(panel.images, panel.context, CONFIG)
        affine = gather(teacher_all(model, reconstructed), panel.targets)
        initial, initial_swapped = predictor_losses(model, panel, frozen_target)

        checkpoint = Path(directory) / 'trained.pt'
        train_smoke(config=CONFIG, seed=seed, steps=steps, checkpoint=checkpoint)
        model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cpu')['model'])
        trained, trained_swapped = predictor_losses(model, panel, frozen_target)
    position_loss, affine_loss = (loss_by_image(control, frozen_target) for control in (fixed_position, affine))
    return dict(
        seed=seed,
        trained_vs_initial=paired_loss_summary(initial, trained),
        trained_vs_position_only=paired_loss_summary(position_loss, trained),
        trained_vs_affine=paired_loss_summary(affine_loss, trained),
        initial_context_recovery=paired_loss_summary(torch.stack(initial_swapped).mean(0), initial),
        trained_context_recovery=paired_loss_summary(torch.stack(trained_swapped).mean(0), trained),
    )


def evaluate():
    panel = make_panel()
    rows = [compare_seed(seed, panel) for seed in SEEDS]
    summaries = {
        name: {field: mean(row[name][field] for row in rows)
               for field in ('baseline_mean', 'candidate_mean', 'mean_reduction')}
        for name in rows[0] if name != 'seed'
    }
    root = Path(__file__).resolve().parent.parent
    return dict(scope='Generated spatial patterns with a shared scoring panel', config=config_dict(CONFIG),
                seeds=list(SEEDS), shifts=list(SHIFTS), steps=STEPS, scored_images=len(panel.images),
                calibration_images=len(panel.calibration), rows=rows, mean_across_seeds=summaries,
                source_sha256={name: file_sha(root / name) for name in SOURCE_FILES},
                runtime=dict(torch=str(torch.__version__), cpu_threads=torch.get_num_threads()))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, default=Path('runs/synthetic-context-controls-20261222/report.json'))
    cli.add_argument('--verify', action='store_true')
    args = cli.parse_args()
    torch.set_num_threads(1)
    try:
        result = evaluate()
        publish_report(args.output, result, verify=args.verify)
    except (ValueError, OSError, RuntimeError) as error:
        cli.error(str(error))
    print(json.dumps(result['mean_across_seeds'], indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
