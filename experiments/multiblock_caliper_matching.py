"""Pair donors with different quadrant moments within common global color bins."""

from math import floor, isfinite

import torch


REGIONAL_GROUPS = ('regional_near', 'regional_far')


@torch.inference_mode()
def match_within_global_bins(global_rgb, quadrant_moments, *, count, cap, width):
    """Keep rows with count disjoint pairs. Process the closest global bins first."""
    rows = len(global_rgb)
    if (not 3 <= rows <= 1000 or type(count) is not int or not 1 <= count <= 16
            or 2 * count >= rows or not all(type(x) in (int, float) and isfinite(x) for x in (cap, width))
            or not 0 < width <= cap <= 1):
        raise ValueError('Use a bounded fitting panel, donor count and positive distance bins')
    for data, dimensions in ((global_rgb, 3), (quadrant_moments, 24)):
        if (data.shape != (rows, dimensions) or data.device.type != 'cpu'
                or not data.is_floating_point() or not torch.isfinite(data).all()
                or (data < 0).any() or (data > 1).any()):
            raise ValueError('RGB descriptors must align and have finite values in [0, 1]')
    global_rgb = global_rgb.double()
    quadrant_moments = quadrant_moments.double()
    anchors, near, far = [], [], []
    for anchor in range(rows):
        distances = (global_rgb - global_rgb[anchor]).square().mean(dim=1).sqrt()
        regional = (quadrant_moments - quadrant_moments[anchor]).square().mean(dim=1)
        bins = {}
        for donor, distance in enumerate(distances.tolist()):
            if donor != anchor and distance <= cap:
                bins.setdefault(floor(distance / width), []).append(donor)
        pairs = []
        regional_values = regional.tolist()
        for _, donors in sorted(bins.items()):
            ordered = sorted(donors, key=regional_values.__getitem__)
            half = len(ordered) // 2
            pairs.extend((ordered[position], ordered[-position-1]) for position in range(half))
            if len(pairs) >= count:
                break
        if len(pairs) >= count:
            anchors.append(anchor)
            left, right = zip(*pairs[:count], strict=True)
            near.append(left)
            far.append(right)
    return torch.tensor(anchors, dtype=torch.long), {
        name: torch.tensor(offsets, dtype=torch.long).reshape(len(anchors), count)
        for name, offsets in zip(REGIONAL_GROUPS, (near, far), strict=True)
    }
