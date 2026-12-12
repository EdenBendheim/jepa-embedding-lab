"""Save and load fold-specific ridge heads for the edge comparison."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from jepa_lab.analysis.spatial_cache import tensor_sha
from jepa_lab.features import FeatureSet
from jepa_lab.probe_artifacts import load_probe, save_probe
from jepa_lab.ridge import fit_ridge
from jepa_lab.variants.multiblock_train import _digest


class EdgeFoldHeads:
    """Bind a ridge head to its feature source, view, and held fold."""

    def __init__(self, directory, features, labels, folds, identity, *, replay=False):
        self.directory = Path(directory)
        self.features, self.labels, self.folds = features, labels, folds
        self.identity, self.replay = identity, replay
        self.states = {}
        self.fitted = 0

    def _fold_data(self, key, fold):
        values = self.features[key]
        scoring = self.folds == fold
        metadata = dict(
            kind='fixed CIFAR-10 fitting folds for the regional edge comparison',
            panel_sha256=_digest(self.identity), source_view=key, fold=fold,
            fold_sha256=_digest(self.folds.tolist()), values_sha256=tensor_sha(values),
        )
        selection_sha = _digest(metadata)
        result = []
        for partition, keep in (('train', ~scoring), ('validation', scoring)):
            features, labels = values[keep], self.labels[keep]
            positions = tuple(keep.nonzero().flatten().tolist())
            artifact_sha = _digest(dict(features=tensor_sha(features), labels=tensor_sha(labels), positions=positions))
            result.append(FeatureSet(features, labels, positions, partition, self.identity['manifest_file_sha256'],
                                     selection_sha, metadata, artifact_sha))
        return tuple(result)

    def __call__(self, key, fold, features, labels, config):
        train, scoring = self._fold_data(key, fold)
        if not torch.equal(features, train.features) or not torch.equal(labels, train.labels):
            raise ValueError('Ridge fitting rows differ from the bound edge panel')
        artifact = self.directory / (_digest(dict(selection=train.selection_sha256, alpha=config.alpha)) + '.pt')
        if not artifact.exists():
            if self.replay:
                raise ValueError(f'Required saved ridge head is missing for {key}, fold {fold}')
            probe = fit_ridge(features, labels, config)
            self.directory.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=self.directory) as work:
                staged = Path(work) / 'head.pt'
                save_probe(staged, probe, train, scoring)
                try:
                    os.link(staged, artifact)
                    self.fitted += 1
                except FileExistsError:
                    pass
        probe, report = load_probe(artifact, train, scoring)
        if probe.config != config:
            raise ValueError('Saved ridge head uses a different penalty')
        self.states[f'{key}/fold{fold}'] = report['state_sha256']
        return probe
