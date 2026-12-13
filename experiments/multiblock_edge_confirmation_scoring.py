"""Score one declared validation panel with fixed heads and paired controls."""

from statistics import mean

import torch

from experiments.multiblock_color_readout import RGB_SOURCE
from experiments.multiblock_color_readout_scoring import ARMS
from experiments.multiblock_edge_comparison import encoder_sources
from experiments.multiblock_edge_panel import EDGE_SOURCE
from experiments.multiblock_edge_scoring import RGB_EDGES
from experiments.multiblock_spatial_scoring import _pair


@torch.inference_mode()
def score_confirmation_heads(features, labels, heads, seeds):
    sources = encoder_sources(seeds)
    expected = {RGB_SOURCE, EDGE_SOURCE, RGB_EDGES, *sources, *(f'{RGB_EDGES}/{source}' for source in sources)}
    if features.keys() != expected or heads.keys() != expected:
        raise ValueError('Frozen heads and features must cover the same declared comparison')
    predictions = {name: heads[name].logits(values).argmax(1) for name, values in features.items()}
    rgb, low_level = predictions[RGB_SOURCE], predictions[RGB_EDGES]
    primary = _pair(labels, rgb, low_level)
    counts = {name: int((values == labels).sum()) for name, values in predictions.items()}
    frozen, augmented = {}, {}
    for source in sources:
        frozen[source] = _pair(labels, low_level, predictions[source])
        augmented[source] = _pair(labels, low_level, predictions[f'{RGB_EDGES}/{source}'])
    matched = {}
    for seed in seeds:
        for arm in ARMS[:2]:
            source = f'{seed}/{arm}'
            random = f'{seed}/random'
            matched[source] = dict(
                standalone=_pair(labels, predictions[random], predictions[source]),
                augmented=_pair(labels, predictions[f'{RGB_EDGES}/{random}'], predictions[f'{RGB_EDGES}/{source}']))
    return dict(rows=len(labels), correct=counts, primary_rgb_edges_vs_rgb=primary,
                edges_vs_rgb=_pair(labels, rgb, predictions[EDGE_SOURCE]),
                frozen_vs_rgb_edges=frozen, augmented_vs_rgb_edges=augmented, matched_random=matched,
                seed_mean_accuracy={
                    arm: dict(standalone=mean(counts[f'{seed}/{arm}'] for seed in seeds) / len(labels),
                              augmented=mean(counts[f'{RGB_EDGES}/{seed}/{arm}'] for seed in seeds) / len(labels))
                    for arm in ARMS})
