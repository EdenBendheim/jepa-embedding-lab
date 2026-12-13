from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from experiments.multiblock_edge_confirmation_heads import load_locked_heads, lock_fitted_heads
from jepa_lab.ridge import RidgeConfig


class EdgeConfirmationHeadsTests(unittest.TestCase):
    def test_locked_heads_bind_fitting_rows_and_refuse_refitting_after_exposure(self):
        labels = torch.arange(10).repeat(2)
        features = {'synthetic': torch.nn.functional.one_hot(labels, 10).float()}
        args = (features, labels, {'protocol': 'synthetic'}, RidgeConfig(.1))
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            heads, context = lock_fitted_heads(directory, *args)
            (directory / 'observation-receipt.json').touch()
            with patch('experiments.multiblock_edge_confirmation_heads.fit_ridge', side_effect=AssertionError('refit')):
                restored, _ = lock_fitted_heads(directory, *args)
                self.assertTrue(torch.equal(restored['synthetic'].weight, heads['synthetic'].weight))
                with self.assertRaisesRegex(ValueError, 'fitting context'):
                    lock_fitted_heads(directory, features, labels.roll(1), *args[2:])
                artifact = directory / 'heads.pt'
                artifact.write_bytes(artifact.read_bytes() + b'x')
                with self.assertRaisesRegex(ValueError, 'bytes differ'):
                    load_locked_heads(directory, context)
                (directory / 'heads-lock.json').unlink()
                with self.assertRaisesRegex(ValueError, 'original frozen head lock'):
                    lock_fitted_heads(directory, *args)
