"""Produce scalar frozen errors for matched RGB donors and spatially shuffled images."""

import torch

from jepa_lab.cifar10 import patchify_rgb
from jepa_lab.variants.multiblock_model import multi_block_forward

from experiments.multiblock_color_errors import DONOR_GROUPS, donor_errors
from experiments.multiblock_quadrant_shuffle import shuffle_within_quadrants
from experiments.multiblock_regional_colors import MATCHES, color_descriptors
from experiments.multiblock_regional_matching import match_donors


VIEWS = ('original', 'quadrant_shuffled')


def _measure_model(model, batches, mask, donors):
    predictions, targets = [], []
    for batch in batches:
        prediction, target = multi_block_forward(model, batch, [mask]*len(batch),
                                                 predictor_grouping='joint')
        predictions.append(prediction)
        targets.append(target)
    # The existing scorer accepts three donor sets in this fixed column order.
    return donor_errors(torch.cat(predictions), torch.cat(targets), donors)


@torch.inference_mode()
def measure_regional_panel(data, indices, models, masks, *, batch_size, donor_count, shuffle_seed):
    if (not 3 <= len(indices) <= 1000 or len(set(indices)) != len(indices)
            or not set(indices).issubset(data.indices) or type(batch_size) is not int
            or not 1 <= batch_size <= 32):
        raise ValueError('Use unique fixed training rows and batches of at most 32')
    if not models or not masks or any(model.training or any(p.requires_grad for p in model.parameters())
                                      for model in models.values()):
        raise ValueError('Use frozen evaluation models and fixed shared masks')
    color_batches = {name: [] for name in MATCHES}
    views = {name: [] for name in VIEWS}
    for start in range(0, len(indices), batch_size):
        rows = indices[start:start+batch_size]
        images, _ = data.read(rows)
        shuffled = shuffle_within_quadrants(images, rows, seed=shuffle_seed)
        original_colors = color_descriptors(images)
        shuffled_colors = color_descriptors(shuffled)
        for name in MATCHES:
            if not torch.allclose(original_colors[name], shuffled_colors[name], atol=1e-7, rtol=0):
                raise ValueError('Within-quadrant shuffle changed the RGB match descriptor')
            color_batches[name].append(original_colors[name])
        views['original'].append(patchify_rgb(images))
        views['quadrant_shuffled'].append(patchify_rgb(shuffled))
    descriptors = {name: torch.cat(batches) for name, batches in color_batches.items()}
    matches = match_donors(descriptors, count=donor_count)
    donors = {name: matches[descriptor] for name, descriptor in zip(DONOR_GROUPS, MATCHES, strict=True)}
    errors = {
        f'{model_name}/{view}': torch.stack([_measure_model(model, batches, mask, donors) for mask in masks])
        for model_name, model in models.items() for view, batches in views.items()
    }
    return errors, descriptors, matches
