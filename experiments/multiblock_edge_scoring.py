"""Measure fixed-head transfer and same-view refits for regional readouts."""

import torch

from experiments.multiblock_color_readout import RGB_SOURCE
from experiments.multiblock_edge_panel import EDGE_SOURCE, VIEWS
from experiments.multiblock_spatial_scoring import _pair
from jepa_lab.analysis.spatial_evaluation import crossfit_ridge
from jepa_lab.probes import validate_probe_data
from jepa_lab.ridge import fit_ridge


RGB_EDGES = 'rgb_plus_edges'
CONTROLS = (RGB_SOURCE, EDGE_SOURCE, RGB_EDGES)


def control_readouts(panel):
    """Return color, edge, and concatenated inputs for each aligned view."""
    features = {f'{source}/{view}': panel[f'{source}/{view}'] for source in CONTROLS[:2] for view in VIEWS}
    if not torch.equal(features[f'{RGB_SOURCE}/original'], features[f'{RGB_SOURCE}/{VIEWS[1]}']):
        raise ValueError('Regional RGB must be identical across the two views')
    for view in VIEWS:
        features[f'{RGB_EDGES}/{view}'] = torch.cat(
            (features[f'{RGB_SOURCE}/{view}'], features[f'{EDGE_SOURCE}/{view}']), dim=1)
    return features


def score_readout_pair(features, source, labels, folds, config, *, head_provider=None):
    """Fit each view and transfer the original head to the altered view."""
    original_key, shuffled_key = (f'{source}/{view}' for view in VIEWS)
    original, shuffled = features[original_key], features[shuffled_key]
    validate_probe_data(shuffled, labels, dimension=original.shape[1])
    transferred = torch.empty_like(labels)

    def get_head(key, fold, values, fit_labels, settings):
        if head_provider is None:
            return fit_ridge(values, fit_labels, settings)
        return head_provider(key, fold, values, fit_labels, settings)

    def original_head(fold, values, fit_labels, settings):
        head = get_head(original_key, fold, values, fit_labels, settings)
        held = folds == fold
        transferred[held] = head.logits(shuffled[held]).argmax(1)
        return head

    original_predictions, original_score = crossfit_ridge(
        original, labels, folds, config=config, fold_provider=original_head)
    shuffled_predictions, shuffled_score = crossfit_ridge(
        shuffled, labels, folds, config=config,
        fold_provider=lambda fold, values, y, settings: get_head(shuffled_key, fold, values, y, settings))
    report = dict(original=original_score, shuffled_refit=shuffled_score,
                  transfer_vs_original=_pair(labels, original_predictions, transferred),
                  refit_vs_transfer=_pair(labels, transferred, shuffled_predictions))
    predictions = dict(original=original_predictions, shuffled_transfer=transferred, shuffled_refit=shuffled_predictions)
    return report, predictions
