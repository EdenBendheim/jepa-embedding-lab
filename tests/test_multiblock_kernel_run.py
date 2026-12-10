import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from experiments import run_multiblock_kernel_20261209 as runner
from experiments.multiblock_audit_panel import _fingerprints
from experiments.multiblock_color_readout import RGB_SOURCE, VIEWS
from experiments.multiblock_color_readout_scoring import ARMS
from experiments.run_multiblock_readout_20261206 import write_panel
from jepa_lab.analysis.spatial_evaluation import stratified_folds
from jepa_lab.variants.multiblock_train import _digest


class RegionalKernelRunTests(unittest.TestCase):
    def test_frozen_cache_replay_preserves_output_and_refuses_changed_folds(self):
        labels = torch.arange(10).repeat(5)
        folds = stratified_folds(labels)
        identity = dict(folds_sha256=_digest(folds.tolist()))
        panel = {f'29/{arm}/{view}': torch.ones((len(labels), 8))
                 for arm in ARMS for view in VIEWS}
        panel.update({f'{RGB_SOURCE}/{view}': torch.zeros((len(labels), 24)) for view in VIEWS})
        residual = dict(readout_identity=identity, rows=len(labels), labels_sha256=_digest(labels.tolist()),
                        features_sha256=_digest(_fingerprints(panel)))
        pilot = dict(seeds=[29], config=dict(embedding_dim=2), ridge_alpha=.1, folds=5, fold_seed=29)
        published = {'mean_accuracy': {RGB_SOURCE: {view: dict(original_head=.1, same_view_head=.1)
                                                  for view in VIEWS}}}
        with TemporaryDirectory() as folder:
            protocol, predecessor, results, cache, report_file = (
                Path(folder) / name for name in ('protocol.json', 'old.json', 'results.json', 'cache.pt', 'report.json'))
            protocol.write_text(json.dumps(dict(version=1, views=VIEWS, projection_alpha=.01, classifier_alpha=.1,
                                                experiment_files={})))
            predecessor.write_text(json.dumps(residual))
            results.write_text(json.dumps(published))
            write_panel(cache, identity, labels, panel)
            with (patch.object(runner, 'PROTOCOL', protocol),
                  patch.object(runner, 'RESIDUAL_PROTOCOL', predecessor),
                  patch.object(runner, 'READOUT_RESULTS', results),
                  patch.object(runner, 'load_readout', return_value=({}, pilot, {}))):
                first = runner.run(cache, report_file)
                contents = report_file.read_bytes()
                self.assertEqual(first, runner.run(cache, report_file))
                self.assertTrue(first['linear_rgb_counts_reproduced'])
                pilot['fold_seed'] = 30
                with self.assertRaisesRegex(ValueError, 'Classifier folds differ'):
                    runner.run(cache, report_file)
                self.assertEqual(contents, report_file.read_bytes())
