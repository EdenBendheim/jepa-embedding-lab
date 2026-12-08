from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from experiments.multiblock_audit_panel import _fingerprints
from experiments.run_multiblock_residual_20261207 import read_panel
from jepa_lab.variants.multiblock_train import _digest


class RegionalResidualCacheTests(unittest.TestCase):
    def test_rejects_self_consistent_cache_with_changed_tensor_values(self):
        labels = torch.arange(10).repeat(2)
        features = {'synthetic/original': torch.ones((20, 2))}
        expected = {'synthetic/original': 2}
        identity = {'folds_sha256': 'synthetic'}
        hashes = _fingerprints(features)
        protocol = dict(readout_identity=identity, rows=20, labels_sha256=_digest(labels.tolist()),
                        features_sha256=_digest(hashes))
        with TemporaryDirectory() as directory:
            cache = Path(directory) / 'features.pt'
            torch.save(dict(identity=identity, labels=labels, features=features, feature_sha256=hashes), cache)
            actual_labels, panel = read_panel(cache, protocol, expected)
            torch.testing.assert_close(actual_labels, labels)
            torch.testing.assert_close(panel['synthetic/original'], features['synthetic/original'])

            features['synthetic/original'][0, 1] += 1
            torch.save(dict(identity=identity, labels=labels, features=features,
                            feature_sha256=_fingerprints(features)), cache)
            with self.assertRaisesRegex(ValueError, 'feature values differ'):
                read_panel(cache, protocol, expected)
