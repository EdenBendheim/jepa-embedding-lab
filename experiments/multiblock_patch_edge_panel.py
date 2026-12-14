"""Read matched patch edge controls on original and independently shuffled views."""

import torch

from experiments.multiblock_color_readout import RGB_SOURCE
from experiments.multiblock_edge_features import quadrant_edge_statistics
from experiments.multiblock_edge_panel import EDGE_SOURCE, VIEWS as OLD_VIEWS
from experiments.multiblock_patch_edges import quadrant_patch_edges
from experiments.multiblock_quadrant_shuffle import shuffle_within_quadrants
from jepa_lab.analysis.color_statistics import quadrant_rgb_statistics


INTERIOR = 'within_patch_edges'
BOUNDARY = 'across_patch_edges'
SOURCES = (RGB_SOURCE, EDGE_SOURCE, INTERIOR, BOUNDARY)


def view_names(seeds):
    if not seeds or len(seeds) != len(set(seeds)) or any(type(seed) is not int or not 0 <= seed < 2**63 for seed in seeds):
        raise ValueError('Use distinct valid shuffle seeds')
    return ('original', *(f'shuffle_{seed}' for seed in seeds))


def verify_patch_panel(panel, reference, seeds):
    views = view_names(seeds)
    if panel.keys() != {f'{source}/{view}' for source in SOURCES for view in views}:
        raise ValueError('Patch edge panel differs from the declared sources or views')
    for source, view, prior_view in (
            (RGB_SOURCE, 'original', OLD_VIEWS[0]), (EDGE_SOURCE, 'original', OLD_VIEWS[0]),
            (EDGE_SOURCE, views[1], OLD_VIEWS[1])):
        if not torch.equal(panel[f'{source}/{view}'], reference[f'{source}/{prior_view}']):
            raise ValueError('Patch edge panel differs from the December 11 anchor')
    for source in (RGB_SOURCE, INTERIOR):
        original = panel[f'{source}/original']
        if any(not torch.equal(panel[f'{source}/{view}'], original) for view in views[1:]):
            raise ValueError('RGB and within-patch features must be invariant across the shuffle views')


@torch.inference_mode()
def extract_patch_panel(data, indices, reference, seeds, *, batch_size):
    views = view_names(seeds)
    if (not 1 <= len(indices) <= 1000 or len(indices) != len(set(indices))
            or not set(indices).issubset(data.indices) or type(batch_size) is not int or not 1 <= batch_size <= 32):
        raise ValueError('Use a bounded batch size and distinct rows from the fixed fitting split')
    parts = {f'{source}/{view}': [] for source in SOURCES for view in views}
    for start in range(0, len(indices), batch_size):
        batch = indices[start:start + batch_size]
        images, labels = data.read(batch)
        if labels.tolist() != [data.labels[index] for index in batch]:
            raise ValueError('Observed labels differ from the fixed fitting order')
        rgb = quadrant_rgb_statistics(images)
        interior, boundary = quadrant_patch_edges(images)
        parts[f'{RGB_SOURCE}/original'].append(rgb)
        parts[f'{EDGE_SOURCE}/original'].append(quadrant_edge_statistics(images))
        parts[f'{INTERIOR}/original'].append(interior)
        parts[f'{BOUNDARY}/original'].append(boundary)
        for seed, view in zip(seeds, views[1:], strict=True):
            shuffled = shuffle_within_quadrants(images, batch, seed=seed)
            shuffled_inside, shuffled_boundary = quadrant_patch_edges(shuffled)
            if (not torch.allclose(rgb, quadrant_rgb_statistics(shuffled), atol=1e-7, rtol=0)
                    or not torch.allclose(interior, shuffled_inside, atol=1e-7, rtol=0)):
                raise ValueError('Shuffle changed regional RGB or within-patch moments')
            parts[f'{RGB_SOURCE}/{view}'].append(rgb)
            parts[f'{EDGE_SOURCE}/{view}'].append(quadrant_edge_statistics(shuffled))
            parts[f'{INTERIOR}/{view}'].append(interior)
            parts[f'{BOUNDARY}/{view}'].append(shuffled_boundary)
    panel = {name: torch.cat(values) for name, values in parts.items()}
    verify_patch_panel(panel, reference, seeds)
    return panel
