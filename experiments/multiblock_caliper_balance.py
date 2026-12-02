"""Audit support, donor reuse, and residual color imbalance within pairs."""

from math import isfinite

import torch

from experiments.multiblock_caliper_matching import REGIONAL_GROUPS


def balance_shapes(rows, pairs):
    return dict(support=(rows,), labels=(rows,), offsets=(rows, pairs, 2),
                anchor_rgb=(rows, 3), rgb=(rows, pairs, 2, 3), regional_rms=(rows, pairs, 2))


def donor_balance(descriptors, anchors, donors, labels):
    shapes = balance_shapes(len(labels), donors[REGIONAL_GROUPS[0]].shape[1])
    balance = {name: torch.zeros(shape, dtype=torch.float64) for name, shape in shapes.items()}
    offsets = torch.stack([donors[name] for name in REGIONAL_GROUPS], dim=-1)
    rgb = descriptors['global_mean'].double()
    regional = descriptors['quadrant_moments'].double()
    balance['support'][anchors] = 1
    balance['labels'][:] = labels
    balance['offsets'][anchors] = offsets.double()
    balance['anchor_rgb'][:] = rgb
    balance['rgb'][anchors] = rgb[offsets]
    balance['regional_rms'][anchors] = (regional[offsets] -
                                        regional[anchors, None, None]).square().mean(dim=-1).sqrt()
    return balance


def color_distances(balance, support):
    rgb = balance['rgb'][support]
    signed = rgb - balance['anchor_rgb'][support, None, None]
    return signed, signed.square().mean(dim=-1).sqrt()


def summarize_balance(balance, *, width, cap):
    support = balance['support'] == 1
    if (not support.any() or not ((balance['support'] == 0) | support).all()
            or not (isfinite(width) and isfinite(cap) and 0 < width <= cap)):
        raise ValueError('Use nonempty binary support and valid global bins')
    signed, distances = color_distances(balance, support)
    regional = balance['regional_rms'][support]
    if (not (distances[..., 0] / width).floor().equal((distances[..., 1] / width).floor())
            or (distances > cap).any() or (regional[..., 0] > regional[..., 1]).any()):
        raise ValueError('A pair violates the declared match constraints')
    labels = balance['labels'].long()
    offsets = balance['offsets'][support].long()
    same_label = labels[offsets] == labels[support, None, None]
    change = distances[..., 1] - distances[..., 0]
    regional_change = regional[..., 1] - regional[..., 0]
    return {
        'fitting_rows': len(support),
        'supported_rows': int(support.sum()),
        'pairs': distances.shape[0] * distances.shape[1],
        'support_by_class': [
            dict(label=label, fitting=int((labels == label).sum()),
                 supported=int(((labels == label) & support).sum()))
            for label in labels.unique().tolist()
        ],
        'groups': {
            group: dict(global_rms_mean=float(distances[..., index].mean()),
                        quadrant_rms_mean=float(regional[..., index].mean()),
                        same_anchor_class_fraction=float(same_label[..., index].double().mean()),
                        distinct_donors=int(offsets[..., index].unique().numel()))
            for index, group in enumerate(REGIONAL_GROUPS)
        },
        'paired_abs_global_rms_difference_mean': float(change.abs().mean()),
        'paired_abs_global_rms_difference_max': float(change.abs().max()),
        'far_minus_near_signed_rgb_mean': (signed[..., 1, :] - signed[..., 0, :]).mean(dim=(0, 1)).tolist(),
        'far_minus_near_quadrant_rms_mean': float(regional_change.mean()),
        'regional_ties': int((regional_change == 0).sum()),
        'same_donor_class_pairs': int((labels[offsets[..., 0]] == labels[offsets[..., 1]]).sum()),
        'max_donor_uses': int(offsets.flatten().bincount().max()),
    }
