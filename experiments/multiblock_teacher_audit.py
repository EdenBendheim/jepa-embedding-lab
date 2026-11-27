"""Score fixed predictors and reindexed teacher targets on training images only."""

import torch
from torch.nn.functional import layer_norm

from jepa_lab.model import JEPA
from jepa_lab.variants.multiblock_model import multi_block_forward

from experiments.multiblock_teacher_controls import teacher_contrasts, teacher_errors
from experiments.multiblock_teacher_views import content_views, half_grid_relabel


@torch.inference_mode()
def relabeled_teacher_tokens(model, patches):
    moved, mapping = half_grid_relabel(patches)
    slots = torch.arange(64).expand(len(patches), -1)
    return model.target_encoder(moved, slots)[:, mapping]


@torch.inference_mode()
def measure_teacher_panel(data, indices, models, masks, *, batch_size):
    """Read each fitting image once; share masks, donor batches and views."""
    if (type(batch_size) is not int or not 2 <= batch_size <= 32 or not 1 <= len(indices) <= 1000
            or len(indices) % batch_size or len(set(indices)) != len(indices)
            or not set(indices).issubset(data.indices)):
        raise ValueError('Use unique fixed training rows divisible into equal batches')
    if not masks or not models or any(not isinstance(model, JEPA) or model.training
                                       or any(p.requires_grad for p in model.parameters())
                                       for model in models.values()):
        raise ValueError('Audit requires frozen evaluation models and shared masks')
    totals = {}
    for start in range(0, len(indices), batch_size):
        images, _ = data.read(indices[start:start+batch_size])
        views = content_views(images)
        for name, model in models.items():
            moved = relabeled_teacher_tokens(model, views['original'])
            for view, patches in views.items():
                for number, mask in enumerate(masks):
                    predictions, targets = multi_block_forward(model, patches, [mask]*batch_size,
                                                               predictor_grouping='joint')
                    relabeled = None
                    if view == 'original':
                        relabeled = layer_norm(moved[:, torch.tensor(mask.blocks)], (targets.shape[-1],))
                    errors = teacher_errors(predictions, targets, relabeled=relabeled)
                    total = totals.setdefault((name, view, number), dict.fromkeys(errors, 0.))
                    for key, value in errors.items():
                        total[key] += value
    cells = {}
    batches = len(indices) // batch_size
    for (model, view, mask), errors in totals.items():
        normalized = {key: value / batches for key, value in errors.items()}
        cells.setdefault(model, {}).setdefault(view, []).append(
            dict(mask=mask, errors=normalized, contrasts=teacher_contrasts(normalized)))
    return cells
