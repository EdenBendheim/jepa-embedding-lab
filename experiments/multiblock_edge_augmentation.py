"""Test what a frozen embedding adds to the same RGB and edge features."""

from statistics import mean

import torch

from experiments.multiblock_color_readout_scoring import ARMS
from experiments.multiblock_edge_comparison import encoder_sources, frozen_edge_features, score_sources
from experiments.multiblock_edge_panel import VIEWS
from experiments.multiblock_edge_scoring import RGB_EDGES
from experiments.multiblock_spatial_scoring import _pair
from jepa_lab.ridge import RidgeConfig


def augmented_features(panel, seeds):
    base = frozen_edge_features(panel, seeds)
    return {f'{RGB_EDGES}/{source}/{view}': torch.cat((base[f'{RGB_EDGES}/{view}'], base[f'{source}/{view}']), dim=1)
            for source in encoder_sources(seeds) for view in VIEWS}


def compare_edge_augmentation(panel, controls, labels, folds, seeds, *, alpha, head_provider=None):
    """Compare low-level features alone and with matched trained or random encoders."""
    features = augmented_features(panel, seeds)
    sources = [f'{RGB_EDGES}/{source}' for source in encoder_sources(seeds)]
    reports, predictions = score_sources(features, sources, labels, folds, RidgeConfig(alpha),
                                         head_provider=head_provider)
    comparisons = {}
    for view, baseline in controls.items():
        with_embeddings = {source: _pair(labels, baseline, predictions[f'{RGB_EDGES}/{source}'][view])
                           for source in encoder_sources(seeds)}
        matched = {f'{seed}/{arm}': _pair(labels, predictions[f'{RGB_EDGES}/{seed}/random'][view],
                                       predictions[f'{RGB_EDGES}/{seed}/{arm}'][view])
                   for seed in seeds for arm in ARMS[:2]}
        comparisons[view] = dict(augmented_vs_rgb_edges=with_embeddings, trained_vs_matched_random=matched,
                                 augmented_mean_accuracy={
                                     arm: mean(with_embeddings[f'{seed}/{arm}']['candidate_correct']
                                               for seed in seeds) / len(labels)
                                     for arm in ARMS
                                 })
    return dict(sources=reports, comparisons=comparisons)
