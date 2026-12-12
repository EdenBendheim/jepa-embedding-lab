from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from experiments.multiblock_edge_heads import EdgeFoldHeads
from experiments.multiblock_edge_panel import VIEWS
from experiments.multiblock_edge_scoring import score_readout_pair
from jepa_lab.analysis.spatial_evaluation import stratified_folds
from jepa_lab.ridge import RidgeConfig


class EdgeFoldHeadTests(unittest.TestCase):
    def test_replay_uses_exact_saved_heads_and_rejects_wrong_fold_artifacts(self):
        labels = torch.arange(10).repeat(5)
        folds = stratified_folds(labels)
        signal = torch.nn.functional.one_hot(labels, 10).float()
        features = {f'synthetic/{view}': signal.roll(shift, dims=0) for shift, view in enumerate(VIEWS)}
        identity = dict(manifest_file_sha256='a' * 64)
        args = (features, 'synthetic', labels, folds, RidgeConfig(.1))
        with TemporaryDirectory() as folder:
            first = EdgeFoldHeads(folder, features, labels, folds, identity)
            expected, _ = score_readout_pair(*args, head_provider=first)
            self.assertEqual(10, first.fitted)
            self.assertEqual(10, len(set(first.states.values())))
            replay = EdgeFoldHeads(folder, features, labels, folds, identity, replay=True)
            with patch('experiments.multiblock_edge_heads.fit_ridge', side_effect=AssertionError('Unexpected fit')):
                actual, _ = score_readout_pair(*args, head_provider=replay)
                self.assertEqual(expected, actual)
                self.assertEqual(first.states, replay.states)
                one, another, *_ = Path(folder).glob('*.pt')
                one.write_bytes(another.read_bytes())
                with self.assertRaisesRegex(ValueError, 'identity'):
                    score_readout_pair(*args, head_provider=replay)
                one.unlink()
                with self.assertRaisesRegex(ValueError, 'head is missing'):
                    score_readout_pair(*args, head_provider=replay)
