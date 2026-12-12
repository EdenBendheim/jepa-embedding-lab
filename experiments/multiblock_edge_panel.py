"""Add a within-quadrant shuffled image view to verified original readouts."""

import torch

from experiments.multiblock_color_readout import RGB_SOURCE
from experiments.multiblock_edge_features import quadrant_edge_statistics
from experiments.multiblock_quadrant_shuffle import shuffle_within_quadrants
from jepa_lab.analysis.color_statistics import quadrant_rgb_statistics
from jepa_lab.analysis.spatial_pool import spatial_mean
from jepa_lab.cifar10 import patchify_rgb
from jepa_lab.embeddings import rgb_config
from jepa_lab.probes import _values


EDGE_SOURCE = 'regional_edge_statistics'
VIEWS = ('original', 'within_quadrant_shuffle')


@torch.inference_mode()
def extend_edge_panel(data, indices, models, originals, *, batch_size, shuffle_seed):
    """Read the ordered fitting rows once and run encoders only on shuffled inputs."""
    if (not 1 <= len(indices) <= 1000 or len(indices) != len(set(indices))
            or not set(indices).issubset(data.indices) or type(batch_size) is not int or not 1 <= batch_size <= 32):
        raise ValueError('Use distinct fitting rows and a batch size from 1 to 32')
    expected = {f'{RGB_SOURCE}/original': 24}
    for name, model in models.items():
        if model.training or any(p.requires_grad for p in model.parameters()):
            raise ValueError('Use frozen evaluation encoders')
        rgb_config(model.config)
        expected[f'{name}/original'] = 4 * model.config.embedding_dim
    if (not models or expected.keys() != originals.keys()
            or {RGB_SOURCE, EDGE_SOURCE}.intersection(models)):
        raise ValueError('Original feature sources must match the frozen encoders')
    for name, width in expected.items():
        _values(originals[name], dimension=width)
        if len(originals[name]) != len(indices):
            raise ValueError('Original feature rows differ from the fitting selection')
    shuffled_view = VIEWS[1]
    parts = {f'{name}/{view}': [] for name, view in (
        (EDGE_SOURCE, 'original'), (EDGE_SOURCE, shuffled_view), *((model, shuffled_view) for model in models)
    )}
    for start in range(0, len(indices), batch_size):
        batch = indices[start:start+batch_size]
        images, labels = data.read(batch)
        if labels.tolist() != [data.labels[index] for index in batch]:
            raise ValueError('Observed labels differ from the fitting row order')
        shuffled = shuffle_within_quadrants(images, batch, seed=shuffle_seed)
        color = quadrant_rgb_statistics(images)
        if (not torch.equal(color, originals[f'{RGB_SOURCE}/original'][start:start+len(batch)])
                or not torch.allclose(color, quadrant_rgb_statistics(shuffled), atol=1e-7, rtol=0)):
            raise ValueError('Original or shuffled regional RGB differs from the verified control')
        parts[f'{EDGE_SOURCE}/original'].append(quadrant_edge_statistics(images))
        parts[f'{EDGE_SOURCE}/{shuffled_view}'].append(quadrant_edge_statistics(shuffled))
        patches = patchify_rgb(shuffled)
        positions = torch.arange(64).expand(len(batch), -1)
        for name, model in models.items():
            parts[f'{name}/{shuffled_view}'].append(spatial_mean(model.context_encoder(patches, positions)))
    return originals | {f'{RGB_SOURCE}/{shuffled_view}': originals[f'{RGB_SOURCE}/original']} | {
        name: torch.cat(values) for name, values in parts.items()}
