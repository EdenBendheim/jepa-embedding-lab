"""Ridge readouts with a separate penalty for appended encoder coefficients."""

import math

import torch
from torch.nn import functional as F

from jepa_lab.probes import validate_probe_data
from jepa_lab.ridge import RidgeConfig, RidgeProbe, fit_ridge


def fit_group_ridge(features, labels, config, *, control_width, encoder_multiplier):
    """Fit on normalized columns, penalizing the encoder block separately."""
    validate_probe_data(features, labels, fitting=True)
    if not isinstance(config, RidgeConfig):
        raise ValueError('Use a validated RidgeConfig')
    width = features.shape[1]
    if (type(control_width) is not int or not 0 < control_width < width
            or type(encoder_multiplier) not in (int, float)
            or not math.isfinite(encoder_multiplier) or not 1 <= encoder_multiplier <= 10_000):
        raise ValueError('Use two nonempty blocks and an encoder multiplier between 1 and 10000')
    if encoder_multiplier == 1:
        return fit_ridge(features, labels, config)

    values = features.detach().double()
    mean = values.mean(0).float()
    std = values.std(0, unbiased=False).float()
    constant = std < 1e-6
    scale = torch.where(constant, torch.ones_like(std), std)
    normalized = ((features.detach() - mean) / scale).double()
    if not all(torch.isfinite(item).all() for item in (mean, scale, normalized)):
        raise ValueError('Ridge normalization produced non-finite values')
    center = normalized.mean(0)
    x = normalized - center
    y = F.one_hot(labels, 10).double()
    prior = y.mean(0)
    target = y - prior
    penalty = torch.full((width,), config.alpha * len(labels), dtype=torch.float64)
    penalty[control_width:] *= encoder_multiplier
    if width <= len(labels):
        gram = x.T @ x + torch.diag(penalty)
        coefficients = torch.linalg.solve(gram, x.T @ target)
    else:
        # Scale the design by the inverse square root of the diagonal
        # penalty, then recover coefficients in the original design.
        inverse_root = penalty.rsqrt()
        whitened = x * inverse_root
        gram = whitened @ whitened.T + torch.eye(len(labels), dtype=torch.float64)
        coefficients = inverse_root[:, None] * (whitened.T @ torch.linalg.solve(gram, target))
    weight = coefficients.T.float()
    bias = (prior - center @ coefficients).float()
    if not torch.isfinite(weight).all() or not torch.isfinite(bias).all():
        raise ValueError('Ridge solve produced non-finite coefficients')
    return RidgeProbe(mean, scale, constant, weight, bias, config)
