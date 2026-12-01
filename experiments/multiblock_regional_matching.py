"""Select nearest donors independently under each ordered RGB descriptor."""

import torch

from experiments.multiblock_regional_colors import MATCHES


@torch.inference_mode()
def match_donors(descriptors, *, count):
    if set(descriptors) != set(MATCHES):
        raise ValueError('Supply all three RGB descriptors')
    rows = len(descriptors['global_mean'])
    if (not 2 <= rows <= 1000 or type(count) is not int or not 1 <= count <= min(16, rows-1)):
        raise ValueError('Use 2–1000 fitting rows and up to 16 non-self donors')

    result = {}
    for name, width in zip(MATCHES, (3, 12, 24), strict=True):
        values = descriptors[name]
        if (values.shape != (rows, width) or values.device.type != 'cpu'
                or not values.is_floating_point() or not torch.isfinite(values).all()
                or (values < 0).any() or (values > 1).any()):
            raise ValueError('RGB descriptors must align and contain finite values in [0, 1]')
        rgb = values.double()
        choices = []
        for start in range(0, rows, 64):
            batch = rgb[start:start+64]
            distances = (batch[:, None] - rgb).square().sum(dim=-1)
            row = torch.arange(len(batch))
            distances[row, start + row] = float('inf')
            choices.append(distances.argsort(dim=1, stable=True)[:, :count])
        result[name] = torch.cat(choices)
    return result
