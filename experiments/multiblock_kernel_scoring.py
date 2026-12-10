"""Compare frozen embeddings after an RBF projection from regional RGB."""

from statistics import mean

import torch
from torch.nn.functional import one_hot

from experiments.multiblock_color_readout import RGB_SOURCE, VIEWS
from experiments.multiblock_color_readout_scoring import ARMS
from experiments.multiblock_spatial_scoring import _pair
from jepa_lab.analysis.spatial_evaluation import crossfit_ridge
from jepa_lab.probes import validate_probe_data
from jepa_lab.ridge import RidgeConfig


def _unit_kernel(fitted, held):
    scale = fitted.diagonal().mean()
    if scale < 1e-12:
        return torch.zeros_like(fitted), torch.zeros_like(held)
    return fitted / scale, held / scale


def _rgb_kernel(fitted, held):
    mean_rgb = fitted.mean(dim=0)
    std = fitted.std(dim=0, unbiased=False)
    scale = torch.where(std < 1e-6, torch.ones_like(std), std)
    fitted, held = (fitted - mean_rgb) / scale, (held - mean_rgb) / scale
    distance_options = {'compute_mode': 'donot_use_mm_for_euclid_dist'}
    distances = torch.cdist(fitted, fitted, **distance_options).square()
    fit_pairs = distances.triu(diagonal=1)
    positive = fit_pairs[fit_pairs > 0]
    if not positive.numel():
        return torch.zeros_like(distances), distances.new_zeros((len(held), len(fitted)))
    bandwidth = positive.median()
    fit_gram = (-distances / bandwidth).exp()
    held_gram = (-torch.cdist(held, fitted, **distance_options).square() / bandwidth).exp()
    fit_column_mean = fit_gram.mean(dim=0)
    fit_grand_mean = fit_column_mean.mean()
    return _unit_kernel(
        fit_gram - fit_column_mean - fit_column_mean[:, None] + fit_grand_mean,
        held_gram - fit_column_mean - held_gram.mean(dim=1, keepdim=True) + fit_grand_mean,
    )


def _residual_kernel(fitted, held):
    center = fitted.mean(dim=0)
    fitted, held = fitted - center, held - center
    return _unit_kernel(fitted @ fitted.T, held @ fitted.T)


def _ridge_logits(fitted, query, targets, config):
    center = targets.mean(dim=0)
    system = fitted + config.alpha * len(fitted) * torch.eye(len(fitted), dtype=fitted.dtype)
    coefficients = torch.linalg.solve(system, targets - center)
    return query @ coefficients + center


def _fold_logits(rgb, embeddings, labels, fitting, projection, classifier):
    fitting_rgb, held_rgb = rgb[fitting].double(), rgb[~fitting].double()
    fit_gram, held_gram = _rgb_kernel(fitting_rgb, held_rgb)
    targets = one_hot(labels[fitting], 10).double()
    results = {'rgb_rbf': _ridge_logits(fit_gram, held_gram, targets, classifier)}
    projection_query = torch.cat((fit_gram, held_gram))
    for name, values in embeddings.items():
        fit_values, held_values = values[fitting].double(), values[~fitting].double()
        fitted, held = _ridge_logits(fit_gram, projection_query, fit_values, projection).split(
            (len(fit_values), len(held_values)))
        fit_residual, held_residual = _residual_kernel(fit_values - fitted, held_values - held)
        results[name] = _ridge_logits(fit_gram + fit_residual, held_gram + held_residual, targets, classifier)
    return results


@torch.inference_mode()
def compare_kernel_readouts(panel, labels, folds, seeds, *, projection_alpha, classifier_alpha):
    """Score the RGB kernel and each additive kernel on matching fitting folds."""
    sources = [f'{seed}/{arm}' for seed in seeds for arm in ARMS]
    expected = {f'{source}/{view}' for source in (*sources, RGB_SOURCE) for view in VIEWS}
    if not seeds or len(seeds) != len(set(seeds)) or set(panel) != expected:
        raise ValueError('Use every declared encoder and the RGB control on all views')
    projection, classifier = RidgeConfig(projection_alpha), RidgeConfig(classifier_alpha)
    reports = {}
    for view in VIEWS:
        rgb = panel[f'{RGB_SOURCE}/{view}']
        validate_probe_data(rgb, labels, dimension=24, fitting=True)
        linear, _ = crossfit_ridge(rgb, labels, folds, config=classifier)
        embeddings = {name: panel[f'{name}/{view}'] for name in sources}
        for values in embeddings.values():
            validate_probe_data(values, labels)
        predictions = {name: torch.empty_like(labels) for name in ('rgb_rbf', *sources)}
        for fold in folds.unique(sorted=True).tolist():
            fitting = folds != fold
            for name, logits in _fold_logits(rgb, embeddings, labels, fitting, projection, classifier).items():
                predictions[name][~fitting] = logits.argmax(1)
        rgb_prediction = predictions['rgb_rbf']
        pairs = {source: _pair(labels, rgb_prediction, predictions[source]) for source in sources}
        matched = {f'{seed}/{arm}': _pair(labels, predictions[f'{seed}/random'], predictions[f'{seed}/{arm}'])
                   for seed in seeds for arm in ARMS[:2]}
        reports[view] = dict(linear_to_rbf_rgb=_pair(labels, linear, rgb_prediction),
                             combined_vs_rbf_rgb=pairs, combined_vs_matched_random=matched,
                             combined_mean_accuracy={
                                 arm: mean(pairs[f'{seed}/{arm}']['candidate_correct'] for seed in seeds) / len(labels)
                                 for arm in ARMS})
    return reports
