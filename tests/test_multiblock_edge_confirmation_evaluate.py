from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments import evaluate_multiblock_edge_confirmation_20261212 as runner


class EdgeConfirmationEvaluateTests(unittest.TestCase):
    def test_missing_receipt_stops_before_checkpoints_or_feature_extraction(self):
        args = SimpleNamespace(directory=Path('synthetic'), exposure=Path('prior.json'))
        with (patch.object(runner, 'validate_destination'),
              patch.object(runner, 'load_fitting', return_value=({'alpha': .1}, {}, [], {}, {}, {})),
              patch.object(runner, 'fit_context'),
              patch.object(runner, 'load_locked_heads'),
              patch.object(runner, 'load_data', return_value=(None, None)),
              patch.object(runner, 'open_registered_rows', side_effect=ValueError('missing receipt')),
              patch.object(runner, 'reopen_teacher_sources') as reopen,
              patch.object(runner, 'extract_confirmation_features') as extract):
            with self.assertRaisesRegex(ValueError, 'missing receipt'):
                runner.run(args)
            reopen.assert_not_called()
            extract.assert_not_called()
