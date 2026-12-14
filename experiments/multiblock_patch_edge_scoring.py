"""Fit identical ridge recipes to pooled and split patch edge inputs."""

import torch

from experiments.multiblock_color_readout import RGB_SOURCE
from experiments.multiblock_edge_panel import EDGE_SOURCE
from experiments.multiblock_edge_scoring import RGB_EDGES
from experiments.multiblock_patch_edge_panel import BOUNDARY, INTERIOR, view_names
from experiments.multiblock_spatial_scoring import _pair
from jepa_lab.analysis.spatial_evaluation import crossfit_ridge
from jepa_lab.probes import validate_probe_data
from jepa_lab.ridge import RidgeConfig, fit_ridge


RGB_INTERIOR = 'rgb_plus_within_patch'
RGB_BOUNDARY = 'rgb_plus_across_patch'
RGB_SPLIT = 'rgb_plus_split_edges'
READOUTS = {
    RGB_SOURCE: (RGB_SOURCE,), RGB_EDGES: (RGB_SOURCE, EDGE_SOURCE),
    RGB_INTERIOR: (RGB_SOURCE, INTERIOR), RGB_BOUNDARY: (RGB_SOURCE, BOUNDARY),
    RGB_SPLIT: (RGB_SOURCE, INTERIOR, BOUNDARY),
}


def patch_readout_features(panel, seeds):
    return {f'{name}/{view}': torch.cat([panel[f'{part}/{view}'] for part in parts], dim=1)
            for name, parts in READOUTS.items() for view in view_names(seeds)}


def _score_source(features, source, views, labels, folds, config, head_provider):
    values = {view: features[f'{source}/{view}'] for view in views}
    for view, rows in values.items():
        if view != 'original':
            validate_probe_data(rows, labels, dimension=values['original'].shape[1])
    transfer = {view: torch.empty_like(labels) for view in views[1:]}

    def head(view, fold, rows, fit_labels, settings):
        if head_provider is None:
            return fit_ridge(rows, fit_labels, settings)
        return head_provider(f'{source}/{view}', fold, rows, fit_labels, settings)

    def original_head(fold, rows, fit_labels, settings):
        fitted = head('original', fold, rows, fit_labels, settings)
        held = folds == fold
        for view, prediction in transfer.items():
            prediction[held] = fitted.logits(values[view][held]).argmax(1)
        return fitted

    original, score = crossfit_ridge(values['original'], labels, folds, config=config, fold_provider=original_head)
    predictions, report = {'original': original}, {'original': score, 'shuffles': {}}
    for view in views[1:]:
        refit, refit_score = crossfit_ridge(
            values[view], labels, folds, config=config,
            fold_provider=lambda fold, rows, fit_labels, settings: head(view, fold, rows, fit_labels, settings))
        predictions[view] = dict(transfer=transfer[view], refit=refit)
        report['shuffles'][view] = dict(transfer_vs_original=_pair(labels, original, transfer[view]),
                                        refit=refit_score, refit_vs_transfer=_pair(labels, transfer[view], refit))
    return report, predictions


def score_patch_readouts(features, labels, folds, seeds, *, alpha, head_provider=None):
    """Use each original head on all shuffled views, then refit each view."""
    views, config = view_names(seeds), RidgeConfig(alpha)
    if features.keys() != {f'{source}/{view}' for source in READOUTS for view in views}:
        raise ValueError('Use the complete declared patch edge readouts')
    results, predictions = {}, {}
    for source in READOUTS:
        results[source], predictions[source] = _score_source(features, source, views, labels, folds, config, head_provider)
    for source in (RGB_SOURCE, RGB_INTERIOR):
        original = predictions[source]['original']
        if any(not torch.equal(original, values) for view in views[1:] for values in predictions[source][view].values()):
            raise ValueError('An invariant readout changed predictions under the patch shuffle')
    return results, predictions
