"""Separate predictor input and teacher input in the paired color audit."""

from itertools import product

import torch

from experiments.multiblock_caliper_errors import paired_errors
from experiments.multiblock_caliper_matching import REGIONAL_GROUPS, match_within_global_bins
from experiments.multiblock_caliper_summary import arm_means, distribution
from experiments.multiblock_regional_colors import color_descriptors
from experiments.multiblock_teacher_views import content_views
from jepa_lab.variants.multiblock_model import multi_block_forward


VIEWS = ('original', 'mean_rgb')
CELLS = tuple(f'{predictor}/{teacher}' for predictor, teacher in product(VIEWS, repeat=2))


@torch.inference_mode()
def measure_crossed_panel(data, indices, models, masks, *, batch_size, donor_count, cap, width):
    rows = len(indices)
    if (not 3 <= rows <= 1000 or len(set(indices)) != rows
            or not set(indices).issubset(data.indices) or type(batch_size) is not int
            or not 1 <= batch_size <= 32):
        raise ValueError('Use unique fixed training rows and batches of at most 32')
    if not models or not masks or any(model.training or any(p.requires_grad for p in model.parameters())
                                      for model in models.values()):
        raise ValueError('Use frozen evaluation models and shared masks')

    batches = {view: [] for view in VIEWS}
    global_rgb, regional = [], []
    for start in range(0, rows, batch_size):
        images, _ = data.read(indices[start:start + batch_size])
        descriptors = color_descriptors(images)
        global_rgb.append(descriptors['global_mean'])
        regional.append(descriptors['quadrant_moments'])
        patches = content_views(images)
        for view in VIEWS:
            batches[view].append(patches[view])
    anchors, donors = match_within_global_bins(torch.cat(global_rgb), torch.cat(regional),
        count=donor_count, cap=cap, width=width)
    if not len(anchors):
        raise ValueError('No supported fitting anchors for this match')

    support = torch.zeros(rows, dtype=torch.float64)
    support[anchors] = 1
    offsets = torch.zeros((rows, donor_count, 2), dtype=torch.float64)
    offsets[anchors] = torch.stack([donors[group] for group in REGIONAL_GROUPS], dim=-1).double()
    errors = {}
    for model_name, model in models.items():
        matrices = {cell: torch.zeros((len(masks), rows, 1 + 2 * donor_count), dtype=torch.float64)
                    for cell in CELLS}
        for position, mask in enumerate(masks):
            predictions, targets = {}, {}
            for view in VIEWS:
                outputs = [multi_block_forward(model, batch, [mask] * len(batch),
                           predictor_grouping='joint') for batch in batches[view]]
                predictions[view], targets[view] = (torch.cat(parts) for parts in zip(*outputs, strict=True))
            for cell, matrix in matrices.items():
                predictor, teacher = cell.split('/')
                matrix[position, anchors] = paired_errors(
                    predictions[predictor], targets[teacher], anchors, donors)
        errors.update({f'{model_name}/{cell}': matrix for cell, matrix in matrices.items()})
    return errors, dict(support=support, offsets=offsets)


def summarize_crossed_errors(errors, support):
    """Average pairs and masks per anchor and report paired conditional effects."""
    if not support.any():
        raise ValueError('The crossed report needs at least one supported anchor')
    models = {}
    for key, matrix in errors.items():
        if matrix[:, ~support].count_nonzero():
            raise ValueError('Unsupported rows must not carry model errors')
        model, predictor, teacher = key.rsplit('/', 2)
        models.setdefault(model, {})[f'{predictor}/{teacher}'] = matrix[:, support].mean(dim=0)
    if not models or any(set(cells) != set(CELLS) for cells in models.values()):
        raise ValueError('Each model must have the same four crossed cells')

    seed_scores = {}
    for model, cells in models.items():
        scores, gaps = {}, {}
        for cell, losses in cells.items():
            own = losses[:, 0]
            near, far = losses[:, 1:].chunk(2, dim=1)
            gaps[cell] = (far - near).mean(dim=1)
            scores[cell] = dict(own_mean=float(own.mean()),
                                near_minus_own=distribution(near.mean(dim=1) - own),
                                far_minus_own=distribution(far.mean(dim=1) - own),
                                far_minus_near=distribution(gaps[cell]))
        oo, of, fo, ff = (gaps[cell] for cell in CELLS)
        effects = dict(predictor_at_original_teacher=oo - fo, predictor_at_flat_teacher=of - ff,
                       teacher_at_original_predictor=oo - of, teacher_at_flat_predictor=fo - ff,
                       interaction=oo - fo - of + ff)
        seed_scores[model] = dict(cells=scores, effects={name: distribution(effect)
                                                       for name, effect in effects.items()})
    return dict(seed_scores=seed_scores,
                arm_far_minus_near=arm_means(seed_scores, lambda score: {
                    cell: stats['far_minus_near']['mean'] for cell, stats in score['cells'].items()
                }),
                arm_effects=arm_means(seed_scores, lambda score: {
                    name: stats['mean'] for name, stats in score['effects'].items()
                }))
