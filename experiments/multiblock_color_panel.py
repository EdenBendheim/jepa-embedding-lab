"""Score full-panel donor matches with verified frozen models and fixed masks."""

import torch

from jepa_lab.analysis.color_statistics import rgb_statistics
from jepa_lab.variants.multiblock_model import multi_block_forward

from experiments.multiblock_color_donors import select_donors
from experiments.multiblock_color_errors import donor_errors
from experiments.multiblock_teacher_views import content_views


VIEWS = ('original', 'mean_rgb')


@torch.inference_mode()
def measure_color_panel(data, indices, models, masks, *, batch_size, donor_count, donor_seed):
    if (not 3 <= len(indices) <= 1000 or len(set(indices)) != len(indices)
            or not set(indices).issubset(data.indices) or not 1 <= batch_size <= 32):
        raise ValueError('Use unique fixed training rows and batches of at most 32')
    if not models or not masks or any(model.training or any(p.requires_grad for p in model.parameters())
                                      for model in models.values()):
        raise ValueError('Use frozen evaluation models and fixed shared masks')
    views = {name: [] for name in VIEWS}
    colors = []
    for start in range(0, len(indices), batch_size):
        images, _ = data.read(indices[start:start+batch_size])
        colors.append(rgb_statistics(images)[:, :3])
        patches = content_views(images)
        for name in VIEWS:
            views[name].append(patches[name])
    donors, distances = select_donors(torch.cat(colors), count=donor_count, seed=donor_seed)

    errors = {}
    for model_name, model in models.items():
        for view, batches in views.items():
            masks_scored = []
            for mask in masks:
                predictions, targets = [], []
                for batch in batches:
                    prediction, target = multi_block_forward(model, batch, [mask]*len(batch),
                                                            predictor_grouping='joint')
                    predictions.append(prediction)
                    targets.append(target)
                masks_scored.append(donor_errors(torch.cat(predictions), torch.cat(targets), donors))
            errors[f'{model_name}/{view}'] = torch.stack(masks_scored)
    return errors, distances
