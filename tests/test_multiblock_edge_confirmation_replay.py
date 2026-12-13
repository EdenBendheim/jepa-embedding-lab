from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from experiments.evaluate_multiblock_edge_confirmation_20261212 import build_report
from experiments.multiblock_edge_confirmation_features import confirmation_inputs
from experiments.multiblock_edge_confirmation_heads import lock_fitted_heads
from experiments.replay_multiblock_edge_confirmation_20261212 import run
from experiments.run_multiblock_readout_20261206 import write_panel
from jepa_lab.compare import write_report
from jepa_lab.ridge import RidgeConfig


class EdgeConfirmationReplayTests(unittest.TestCase):
    def test_replay_accepts_the_locked_panel_and_rejects_rehashed_features(self):
        labels = torch.arange(10).repeat(2)
        sources = ['29/prediction_only', '29/position_margin', '29/random']
        raw = dict(regional_rgb_statistics=torch.zeros(20, 24), regional_edge_statistics=torch.ones(20, 24))
        raw.update({name: torch.nn.functional.one_hot(labels, 10).float() for name in sources})
        fitting = confirmation_inputs(raw, sources)
        settings = dict(validation_per_class=2, alpha=.1)
        fitting_identity = dict(protocol='synthetic')
        identity = dict(fitting=fitting_identity, receipt='synthetic')
        data = (settings, fitting, labels, fitting_identity, {'seeds': [29]}, {})
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            heads, _ = lock_fitted_heads(directory, fitting, labels, fitting_identity, RidgeConfig(.1))
            cache = directory / 'validation-features.pt'
            write_panel(cache, identity, labels, raw)
            write_report(directory / 'validation.json', build_report(raw, labels, heads, (29,), identity))
            with (patch('experiments.replay_multiblock_edge_confirmation_20261212.load_fitting', return_value=data),
                  patch('experiments.replay_multiblock_edge_confirmation_20261212.observation_identity',
                        return_value=identity),
                  patch('experiments.multiblock_edge_confirmation_heads.fit_ridge', side_effect=AssertionError('refit'))):
                result = run(SimpleNamespace(directory=directory))
                self.assertEqual(dict(rows=20, heads_verified=9, fits=0, encoder_calls=0), result)
                cache.unlink()
                write_panel(cache, identity, labels, raw | {'29/random': raw['29/random'] + .5})
                with self.assertRaisesRegex(ValueError, 'feature values differ'):
                    run(SimpleNamespace(directory=directory))
