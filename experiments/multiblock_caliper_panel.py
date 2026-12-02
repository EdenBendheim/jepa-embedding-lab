"""Score a fixed fitting panel and its layout and flat-color controls."""

import torch

from experiments.multiblock_caliper_balance import donor_balance
from experiments.multiblock_caliper_errors import paired_errors
from experiments.multiblock_caliper_matching import match_within_global_bins
from experiments.multiblock_quadrant_shuffle import shuffle_within_quadrants
from experiments.multiblock_regional_colors import MATCHES, color_descriptors
from experiments.multiblock_teacher_views import content_views
from jepa_lab.cifar10 import patchify_rgb
from jepa_lab.variants.multiblock_model import multi_block_forward


VIEWS = ('original', 'quadrant_shuffled', 'mean_rgb')


@torch.inference_mode()
def measure_caliper_panel(data, indices, models, masks, *, batch_size, donor_count,
                          cap, width, shuffle_seed):
    rows = len(indices)
    if (not 3 <= rows <= 1000 or len(set(indices)) != rows
            or not set(indices).issubset(data.indices) or type(batch_size) is not int
            or not 1 <= batch_size <= 32):
        raise ValueError('Use unique fixed training rows and batches of at most 32')
    if not models or not masks or any(model.training or any(p.requires_grad for p in model.parameters())
                                      for model in models.values()):
        raise ValueError('Use frozen evaluation models and shared masks')
    views = {name: [] for name in VIEWS}
    descriptors = {name: [] for name in MATCHES}
    labels = []
    for start in range(0, rows, batch_size):
        batch_indices = indices[start:start + batch_size]
        images, batch_labels = data.read(batch_indices)
        labels.append(batch_labels)
        original = color_descriptors(images)
        shuffled = shuffle_within_quadrants(images, batch_indices, seed=shuffle_seed)
        for name, values in color_descriptors(shuffled).items():
            if not torch.allclose(original[name], values, atol=1e-7, rtol=0):
                raise ValueError('Within-quadrant shuffle changed an RGB descriptor')
            descriptors[name].append(original[name])
        patches = content_views(images)
        views['original'].append(patches['original'])
        views['mean_rgb'].append(patches['mean_rgb'])
        views['quadrant_shuffled'].append(patchify_rgb(shuffled))

    descriptors = {name: torch.cat(batches) for name, batches in descriptors.items()}
    anchors, donors = match_within_global_bins(descriptors['global_mean'],
        descriptors['quadrant_moments'], count=donor_count, width=width, cap=cap)
    if not len(anchors):
        raise ValueError('No fitting anchors support the declared number of pairs')
    balance = donor_balance(descriptors, anchors, donors, torch.cat(labels))
    errors = {}
    for model_name, model in models.items():
        for view, batches in views.items():
            matrix = torch.zeros((len(masks), rows, 1 + 2 * donor_count), dtype=torch.float64)
            for position, mask in enumerate(masks):
                outputs = [multi_block_forward(model, batch, [mask] * len(batch),
                           predictor_grouping='joint') for batch in batches]
                predictions, targets = (torch.cat(parts) for parts in zip(*outputs, strict=True))
                matrix[position, anchors] = paired_errors(predictions, targets, anchors, donors)
            errors[f'{model_name}/{view}'] = matrix
    return errors, balance
