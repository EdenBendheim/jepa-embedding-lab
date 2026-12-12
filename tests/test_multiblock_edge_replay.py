import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments.multiblock_color_readout import RGB_SOURCE
from experiments.replay_multiblock_edges_20261211 import run
from experiments.run_multiblock_edges_20261211 import score_panel
from test_multiblock_edge_comparison import edge_fixture


class EdgeReplayTests(unittest.TestCase):
    def test_replay_does_not_fit_and_rejects_report_drift(self):
        panel, labels, folds = edge_fixture()
        identity = dict(reference_identity=dict(folds_sha256='synthetic'), manifest_file_sha256='a' * 64)
        pilot = dict(seeds=[29], ridge_alpha=.1)
        published = {'seed_results': [dict(seed=29, folds_sha256='synthetic',
            quadrants=dict(correct={RGB_SOURCE: 5, 'prediction_only': 50, 'position_margin': 50, 'random': 5}))]}
        inputs = (panel, labels, folds, identity, pilot, published)
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            report, fitted = score_panel(directory, *inputs)
            self.assertEqual(90, fitted)
            output = directory / 'audit.json'
            output.write_text(json.dumps(report))
            with (patch('experiments.replay_multiblock_edges_20261211.load_panel', return_value=inputs) as load,
                  patch('experiments.multiblock_edge_heads.fit_ridge', side_effect=AssertionError('Unexpected fit')),
                  patch('experiments.multiblock_edge_scoring.fit_ridge', side_effect=AssertionError('Unexpected fit'))):
                args = SimpleNamespace(directory=directory)
                self.assertEqual(dict(report=str(output), heads_verified=90, fitted=0), run(args))
                load.assert_called_once_with(args, cache_only=True)
                changed = report | {'classifier_alpha': .2}
                output.write_text(json.dumps(changed))
                with self.assertRaisesRegex(ValueError, 'differ from the original report'):
                    run(args)
                self.assertEqual(changed, json.loads(output.read_text()))
