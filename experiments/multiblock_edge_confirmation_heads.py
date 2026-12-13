"""Lock full-fitting-panel classifiers before any confirmation read."""

import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from experiments.multiblock_audit_panel import _fingerprints
from jepa_lab.analysis.spatial_cache import tensor_sha
from jepa_lab.probe_artifacts import STATE_FIELDS, validate_probe_state
from jepa_lab.ridge import RidgeConfig, RidgeProbe, fit_ridge
from jepa_lab.variants.multiblock_train import _digest


HEAD_LIMIT = 4 * 1024 * 1024


def _publish(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        staged = Path(folder) / path.name
        write(staged)
        try:
            os.link(staged, path)
        except FileExistsError:
            pass


def fit_context(features, labels, identity, config):
    return dict(identity=identity, alpha=config.alpha, fitting_rows=len(labels),
                labels_sha256=tensor_sha(labels), features_sha256=_digest(_fingerprints(features)),
                widths={name: values.shape[1] for name, values in features.items()},
                runtime=dict(torch=str(torch.__version__), threads=torch.get_num_threads()))


def _read_heads(path, context, required_sha=None):
    with path.open('rb') as handle:
        payload = handle.read(HEAD_LIMIT + 1)
    if len(payload) > HEAD_LIMIT:
        raise ValueError('Frozen ridge heads exceed 4 MiB')
    sha = hashlib.sha256(payload).hexdigest()
    if required_sha is not None and sha != required_sha:
        raise ValueError('Frozen ridge head bytes differ from the lock')
    state = torch.load(io.BytesIO(payload), map_location='cpu', weights_only=True)
    if state['context'] != context or state['heads'].keys() != context['widths'].keys():
        raise ValueError('Saved heads differ from their declared fitting sources')
    config = RidgeConfig(context['alpha'])
    heads = {}
    for name, width in context['widths'].items():
        values = state['heads'][name]
        validate_probe_state(values, width)
        heads[name] = RidgeProbe(**values, config=config)
    return heads, sha


def load_locked_heads(directory, context):
    lock = json.loads((directory / 'heads-lock.json').read_text())
    if lock['context'] != context:
        raise ValueError('Frozen ridge head lock differs from the fitting context')
    return _read_heads(directory / 'heads.pt', context, lock['heads_sha256'])[0]


def lock_fitted_heads(directory, features, labels, identity, config):
    """Fit only before observation, or verify and reuse the original lock."""
    context = fit_context(features, labels, identity, config)
    lock = directory / 'heads-lock.json'
    artifact = directory / 'heads.pt'
    if lock.exists():
        return load_locked_heads(directory, context), context
    if ((directory / 'observation-receipt.json').exists()
            or (directory / 'observed-exposure.json').exists()):
        raise ValueError('Observed runs require their original frozen head lock')
    if not artifact.exists():
        heads = {name: fit_ridge(values, labels, config) for name, values in features.items()}
        state = dict(context=context, heads={name: {field: getattr(head, field) for field in STATE_FIELDS}
                                             for name, head in heads.items()})
        _publish(artifact, lambda path: torch.save(state, path))
    _, sha = _read_heads(artifact, context)
    document = dict(context=context, heads_sha256=sha)
    _publish(lock, lambda path: path.write_text(json.dumps(document, indent=2, allow_nan=False) + '\n'))
    return load_locked_heads(directory, context), context
