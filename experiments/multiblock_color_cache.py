"""Save and verify scalar donor losses for replay without images or inference."""

import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from jepa_lab.analysis.spatial_cache import tensor_sha


def _fingerprints(errors, distances):
    return {f'{kind}/{name}': tensor_sha(tensor)
            for kind, tensors in (('errors', errors), ('distances', distances))
            for name, tensor in tensors.items()}


def save_color_cache(path, identity, errors, distances):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = dict(identity=identity, errors=errors, distances=distances,
                 sha256=_fingerprints(errors, distances))
    with TemporaryDirectory(dir=path.parent) as temporary:
        staging = Path(temporary) / path.name
        torch.save(state, staging)
        os.link(staging, path)


def read_color_cache(path, identity, *, error_shapes, distance_shapes):
    with Path(path).open('rb') as stream:
        payload = stream.read(8*1024*1024 + 1)
    if len(payload) > 8*1024*1024:
        raise ValueError('Color audit cache exceeds 8 MiB')
    state = torch.load(io.BytesIO(payload), weights_only=True, map_location='cpu')
    if not isinstance(state, dict) or state.get('identity') != identity:
        raise ValueError('Color audit cache identity changed')
    for kind, shapes in (('errors', error_shapes), ('distances', distance_shapes)):
        tensors = state.get(kind)
        if not isinstance(tensors, dict) or tensors.keys() != shapes.keys():
            raise ValueError('Color audit cache columns changed')
        for name, tensor in tensors.items():
            if (not isinstance(tensor, torch.Tensor) or tensor.shape != shapes[name]
                    or tensor.dtype != torch.float64 or not torch.isfinite(tensor).all()
                    or (tensor < 0).any()):
                raise ValueError('Color audit cache values or shapes changed')
    errors, distances = state['errors'], state['distances']
    if state.get('sha256') != _fingerprints(errors, distances):
        raise ValueError('Color audit cache digests differ')
    return errors, distances
