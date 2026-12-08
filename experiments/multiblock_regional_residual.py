"""Project ordered quadrant embeddings onto a regional RGB basis."""

import torch

from jepa_lab.analysis.reconstruction import fit_reconstruction
from jepa_lab.probes import _values


def regional_rgb_basis(rgb):
    """Retain 24 RGB moments and add squares and within-quadrant mean products."""
    _values(rgb, dimension=24)
    means = rgb.reshape(-1, 4, 6)[:, :, :3]
    mean_products = torch.stack(
        (means[:, :, 0] * means[:, :, 1],
         means[:, :, 0] * means[:, :, 2],
         means[:, :, 1] * means[:, :, 2]), dim=-1)
    return torch.cat((rgb, rgb.square(), mean_products.flatten(1)), dim=1)


def fold_residuals(basis, embeddings, fitting, config):
    """Fit the RGB projection on fitting rows and apply it to both subsets."""
    _values(basis)
    _values(embeddings)
    if (not isinstance(fitting, torch.Tensor) or fitting.dtype != torch.bool
            or fitting.device.type != 'cpu' or fitting.shape != (len(basis),)
            or len(basis) != len(embeddings) or not (~fitting).any()):
        raise ValueError('Use aligned basis and embedding rows with a nonempty scoring subset')
    fit_basis, scoring_basis = basis[fitting], basis[~fitting]
    fit_embeddings, scoring_embeddings = embeddings[fitting], embeddings[~fitting]
    projection = fit_reconstruction(fit_basis, fit_embeddings, config)
    return (fit_embeddings - projection.predict(fit_basis),
            scoring_embeddings - projection.predict(scoring_basis))
