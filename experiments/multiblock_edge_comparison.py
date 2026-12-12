"""Compare frozen feature readouts with same-seed and low-level controls."""

from statistics import mean

from experiments.multiblock_color_readout import RGB_SOURCE
from experiments.multiblock_color_readout_scoring import ARMS
from experiments.multiblock_edge_panel import EDGE_SOURCE, VIEWS
from experiments.multiblock_edge_scoring import CONTROLS, RGB_EDGES, control_readouts, score_readout_pair
from experiments.multiblock_spatial_scoring import _pair
from jepa_lab.ridge import RidgeConfig


def encoder_sources(seeds):
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError('Use distinct declared encoder seeds')
    return [f'{seed}/{arm}' for seed in seeds for arm in ARMS]


def frozen_edge_features(panel, seeds):
    expected = {f'{source}/{view}' for source in (RGB_SOURCE, EDGE_SOURCE, *encoder_sources(seeds)) for view in VIEWS}
    if panel.keys() != expected:
        raise ValueError('Use aligned edge, RGB, and all matched encoder views')
    return panel | control_readouts(panel)


def score_sources(features, sources, labels, folds, config, *, head_provider=None):
    reports, predictions = {}, {}
    for source in sources:
        reports[source], predictions[source] = score_readout_pair(
            features, source, labels, folds, config, head_provider=head_provider)
    return reports, predictions


def compare_frozen_edges(panel, labels, folds, seeds, *, alpha, head_provider=None):
    """Pair encoder outputs with their matching random and regional RGB-plus-edge heads."""
    features = frozen_edge_features(panel, seeds)
    sources = encoder_sources(seeds)
    reports, predictions = score_sources(features, (*CONTROLS, *sources), labels, folds, RidgeConfig(alpha),
                                         head_provider=head_provider)
    comparisons = {}
    for view in predictions[RGB_SOURCE]:
        rgb = predictions[RGB_SOURCE][view]
        controls = predictions[RGB_EDGES][view]
        pairs = {source: _pair(labels, controls, predictions[source][view]) for source in sources}
        matched = {f'{seed}/{arm}': _pair(labels, predictions[f'{seed}/random'][view],
                                       predictions[f'{seed}/{arm}'][view])
                   for seed in seeds for arm in ARMS[:2]}
        comparisons[view] = dict(
            low_level_vs_rgb={source: _pair(labels, rgb, predictions[source][view]) for source in CONTROLS[1:]},
            encoder_vs_rgb_edges=pairs, trained_vs_matched_random=matched,
            encoder_mean_accuracy={
                arm: mean(pairs[f'{seed}/{arm}']['candidate_correct'] for seed in seeds) / len(labels)
                for arm in ARMS
            })
    return dict(sources=reports, comparisons=comparisons), predictions
