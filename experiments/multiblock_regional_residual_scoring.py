"""Compare regional RGB readouts with residuals from matched frozen encoders."""

from statistics import mean

import torch

from experiments.multiblock_color_readout import RGB_SOURCE, VIEWS
from experiments.multiblock_color_readout_scoring import ARMS
from experiments.multiblock_regional_residual import fold_residuals, regional_rgb_basis
from experiments.multiblock_spatial_scoring import _pair
from jepa_lab.analysis.spatial_evaluation import crossfit_ridge
from jepa_lab.ridge import RidgeConfig, fit_ridge


def _predict_residuals(basis, embeddings, labels, folds, projection, classifier):
    residual_predictions = torch.empty_like(labels)
    combined_predictions = torch.empty_like(labels)
    for fold in folds.unique(sorted=True).tolist():
        fitting, scoring = folds != fold, folds == fold
        fitted, held = fold_residuals(basis, embeddings, fitting, projection)
        fit_labels = labels[fitting]
        residual_head = fit_ridge(fitted, fit_labels, classifier)
        combined_head = fit_ridge(torch.cat((basis[fitting], fitted), dim=1), fit_labels, classifier)
        residual_predictions[scoring] = residual_head.logits(held).argmax(1)
        combined_predictions[scoring] = combined_head.logits(
            torch.cat((basis[scoring], held), dim=1)).argmax(1)
    return residual_predictions, combined_predictions


@torch.inference_mode()
def compare_regional_residuals(panel, labels, folds, seeds, *, projection_alpha, classifier_alpha):
    """Fit every projection and classifier on the same fold complements."""
    sources = [f'{seed}/{arm}' for seed in seeds for arm in ARMS]
    expected = {f'{source}/{view}' for source in (*sources, RGB_SOURCE) for view in VIEWS}
    if not seeds or len(seeds) != len(set(seeds)) or set(panel) != expected:
        raise ValueError('Use every declared encoder and the RGB control on all views')
    projection, classifier = RidgeConfig(projection_alpha), RidgeConfig(classifier_alpha)
    reports = {}
    for view in VIEWS:
        rgb = panel[f'{RGB_SOURCE}/{view}']
        basis = regional_rgb_basis(rgb)
        linear, _ = crossfit_ridge(rgb, labels, folds, config=classifier)
        quadratic, _ = crossfit_ridge(basis, labels, folds, config=classifier)
        scores, combined_predictions = {}, {}
        for source in sources:
            residual, combined = _predict_residuals(
                basis, panel[f'{source}/{view}'], labels, folds, projection, classifier)
            scores[source] = dict(residual_vs_rgb=_pair(labels, quadratic, residual),
                                  combined_vs_rgb=_pair(labels, quadratic, combined))
            combined_predictions[source] = combined
        matched_random = {
            f'{seed}/{arm}': _pair(labels, combined_predictions[f'{seed}/random'],
                                  combined_predictions[f'{seed}/{arm}'])
            for seed in seeds for arm in ARMS[:2]
        }
        reports[view] = dict(linear_to_quadratic_rgb=_pair(labels, linear, quadratic),
                             sources=scores, combined_vs_matched_random=matched_random)
        reports[view]['mean_accuracy'] = {
            arm: {mode: mean(scores[f'{seed}/{arm}'][f'{mode}_vs_rgb']['candidate_correct']
                             for seed in seeds) / len(labels)
                  for mode in ('residual', 'combined')}
            for arm in ARMS
        }
    return reports
