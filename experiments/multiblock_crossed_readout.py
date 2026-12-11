"""Cross the quadratic and RBF residual projections with both prior class heads."""

import torch
from torch.nn.functional import one_hot

from experiments.multiblock_kernel_scoring import _residual_kernel, _rgb_kernel, _ridge_logits
from experiments.multiblock_regional_residual import fold_residuals, regional_rgb_basis
from jepa_lab.analysis.spatial_evaluation import crossfit_ridge
from jepa_lab.probes import validate_probe_data
from jepa_lab.ridge import fit_ridge


PROJECTIONS = ('quadratic', 'rbf')
HEADS = ('quadratic_columns', 'additive_kernel')


@torch.inference_mode()
def crossed_readout_predictions(rgb, embeddings, labels, folds, *, projection, classifier):
    """Predict each held row under the same two projections and two class heads."""
    basis = regional_rgb_basis(rgb)
    quadratic_rgb, _ = crossfit_ridge(basis, labels, folds, config=classifier)
    controls = dict(quadratic_columns=quadratic_rgb, additive_kernel=torch.empty_like(labels))
    predictions = {(method, head): {name: torch.empty_like(labels) for name in embeddings}
                   for method in PROJECTIONS for head in HEADS}
    for values in embeddings.values():
        validate_probe_data(values, labels)
    for fold in folds.unique(sorted=True).tolist():
        fitting, scoring = folds != fold, folds == fold
        fit_labels = labels[fitting]
        targets = one_hot(fit_labels, 10).double()
        fit_gram, held_gram = _rgb_kernel(rgb[fitting].double(), rgb[scoring].double())
        controls['additive_kernel'][scoring] = _ridge_logits(
            fit_gram, held_gram, targets, classifier).argmax(1)
        projection_query = torch.cat((fit_gram, held_gram))
        fit_basis, held_basis = basis[fitting], basis[scoring]
        for source, values in embeddings.items():
            fit_values, held_values = values[fitting].double(), values[scoring].double()
            fit_rgb, held_rgb = _ridge_logits(fit_gram, projection_query, fit_values, projection).split(
                (len(fit_values), len(held_values)))
            residuals = {
                'quadratic': fold_residuals(basis, values, fitting, projection),
                'rbf': (fit_values - fit_rgb, held_values - held_rgb),
            }
            for method, (fitted, held) in residuals.items():
                fit_columns = torch.cat((fit_basis, fitted.float()), dim=1)
                held_columns = torch.cat((held_basis, held.float()), dim=1)
                column_head = fit_ridge(fit_columns, fit_labels, classifier)
                predictions[method, 'quadratic_columns'][source][scoring] = column_head.logits(held_columns).argmax(1)
                fit_residual, held_residual = _residual_kernel(fitted.double(), held.double())
                kernel_logits = _ridge_logits(fit_gram + fit_residual, held_gram + held_residual, targets, classifier)
                predictions[method, 'additive_kernel'][source][scoring] = kernel_logits.argmax(1)
    return controls, predictions
