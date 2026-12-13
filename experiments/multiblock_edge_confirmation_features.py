"""Build identical original-view inputs for fitting and fresh evaluation."""

import torch

from experiments.multiblock_color_readout import RGB_SOURCE
from experiments.multiblock_edge_features import quadrant_edge_statistics
from experiments.multiblock_edge_panel import EDGE_SOURCE
from experiments.multiblock_edge_scoring import RGB_EDGES
from jepa_lab.analysis.color_statistics import quadrant_rgb_statistics
from jepa_lab.analysis.spatial_pool import spatial_mean
from jepa_lab.cifar10 import patchify_rgb
from jepa_lab.embeddings import rgb_config
from jepa_lab.probes import _values


def confirmation_inputs(panel, sources):
    """Use the same controls and augmentation on fitting and confirmation rows."""
    if panel.keys() != {RGB_SOURCE, EDGE_SOURCE, *sources}:
        raise ValueError('Use the declared frozen original sources and both low-level controls')
    rgb, edges = panel[RGB_SOURCE], panel[EDGE_SOURCE]
    _values(rgb, dimension=24)
    _values(edges, dimension=24)
    for values in panel.values():
        _values(values)
        if len(values) != len(rgb):
            raise ValueError('Confirmation feature rows must align')
    low_level = torch.cat((rgb, edges), dim=1)
    return panel | {RGB_EDGES: low_level} | {
        f'{RGB_EDGES}/{source}': torch.cat((low_level, panel[source]), dim=1) for source in sources}


@torch.inference_mode()
def extract_confirmation_features(read, indices, models, labels, *, batch_size):
    """Index an authorized ordered selection, with no encoder or readout fitting."""
    if (not 1 <= len(indices) <= 1000 or len(set(indices)) != len(indices)
            or type(batch_size) is not int or not 1 <= batch_size <= 32):
        raise ValueError('Use 1–1000 unique ordered rows and a batch size from 1 to 32')
    if (not models or {RGB_SOURCE, EDGE_SOURCE}.intersection(models)
            or any(model.training or any(p.requires_grad for p in model.parameters()) for model in models.values())):
        raise ValueError('Use frozen evaluation encoders')
    for model in models.values():
        rgb_config(model.config)
    parts = {name: [] for name in (RGB_SOURCE, EDGE_SOURCE, *models)}
    for start in range(0, len(indices), batch_size):
        batch = indices[start:start+batch_size]
        images, observed = read(batch)
        if observed.tolist() != [labels[index] for index in batch]:
            raise ValueError('Observed labels differ from the authorized row order')
        parts[RGB_SOURCE].append(quadrant_rgb_statistics(images))
        parts[EDGE_SOURCE].append(quadrant_edge_statistics(images))
        patches = patchify_rgb(images)
        positions = torch.arange(64).expand(len(batch), -1)
        for name, model in models.items():
            parts[name].append(spatial_mean(model.context_encoder(patches, positions)))
    return {name: torch.cat(chunks) for name, chunks in parts.items()}
