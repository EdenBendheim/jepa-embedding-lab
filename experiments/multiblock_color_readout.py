"""Read frozen quadrant features after removing color variation within regions."""

import torch

from experiments.multiblock_teacher_views import content_views
from jepa_lab.analysis.color_statistics import quadrant_rgb_statistics, rgb_statistics
from jepa_lab.analysis.spatial_pool import spatial_mean
from jepa_lab.embeddings import rgb_config


VIEWS = ('original', 'quadrant_mean', 'mean_rgb')
RGB_SOURCE = 'regional_rgb_statistics'


def patch_views(images):
    views = content_views(images)
    patches = views['original']
    cells = patches.reshape(len(images), 2, 4, 2, 4, 3, 16)
    pooled = cells.double().mean(dim=(2, 4, 6), keepdim=True).float()
    quadrant_mean = pooled.expand_as(cells).reshape_as(patches)
    return dict(original=patches, quadrant_mean=quadrant_mean, mean_rgb=views['mean_rgb'])


@torch.inference_mode()
def regional_rgb_views(images):
    original = quadrant_rgb_statistics(images)
    quadrant_means = original.clone().reshape(len(images), 4, 6)
    quadrant_means[:, :, 3:] = 0
    global_means = rgb_statistics(images)
    global_means[:, 3:] = 0
    return dict(original=original, quadrant_mean=quadrant_means.flatten(1),
                mean_rgb=global_means.repeat(1, 4))


@torch.inference_mode()
def extract_color_readouts(data, indices, models, *, batch_size):
    """Read a fixed fitting selection once and run each frozen context encoder."""
    if (not 1 <= len(indices) <= 1000 or len(set(indices)) != len(indices)
            or not set(indices).issubset(data.indices) or type(batch_size) is not int
            or not 1 <= batch_size <= 32):
        raise ValueError('Use unique fitting rows and a batch size from 1 to 32')
    if not models or RGB_SOURCE in models or any(
        model.training or any(p.requires_grad for p in model.parameters()) for model in models.values()
    ):
        raise ValueError('Use frozen evaluation models and a separate RGB control')
    for model in models.values():
        rgb_config(model.config)
    parts = {f'{name}/{view}': [] for name in (*models, RGB_SOURCE) for view in VIEWS}
    for start in range(0, len(indices), batch_size):
        batch = indices[start:start + batch_size]
        images, labels = data.read(batch)
        if labels.tolist() != [data.labels[index] for index in batch]:
            raise ValueError('Observed labels differ from the fitting selection')
        patches = patch_views(images)
        positions = torch.arange(64).expand(len(batch), -1)
        for view, values in regional_rgb_views(images).items():
            parts[f'{RGB_SOURCE}/{view}'].append(values)
        for name, model in models.items():
            for view, values in patches.items():
                tokens = model.context_encoder(values, positions)
                parts[f'{name}/{view}'].append(spatial_mean(tokens))
    return {key: torch.cat(values) for key, values in parts.items()}
