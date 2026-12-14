from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments.multiblock_color_readout import RGB_SOURCE
from experiments.multiblock_edge_panel import EDGE_SOURCE
from experiments.multiblock_edge_scoring import RGB_EDGES
from experiments.multiblock_patch_edge_panel import BOUNDARY, INTERIOR, view_names
from experiments.multiblock_patch_edge_scoring import RGB_BOUNDARY, RGB_INTERIOR, score_patch_readouts
from experiments.replay_multiblock_patch_edges_20261213 import run
from experiments.run_multiblock_patch_edges_20261213 import build_report
from jepa_lab.compare import write_report
from test_multiblock_patch_edge_scoring import patch_fixture


class PatchEdgeReplayTests(unittest.TestCase):
    def test_reuses_all_original_and_shuffle_heads_and_checks_the_original_report(self):
        features, labels, folds, seeds = patch_fixture()
        raw = {}
        for view in view_names(seeds):
            raw[f'{RGB_SOURCE}/{view}'] = features[f'{RGB_SOURCE}/{view}']
            for source, combined in ((EDGE_SOURCE, RGB_EDGES), (INTERIOR, RGB_INTERIOR), (BOUNDARY, RGB_BOUNDARY)):
                raw[f'{source}/{view}'] = features[f'{combined}/{view}'][:, 24:]
        scored, _ = score_patch_readouts(features, labels, folds, seeds, alpha=.1)
        prior_sources = {}
        for source in (RGB_SOURCE, RGB_EDGES):
            original = scored[source]['original']
            shuffled = scored[source]['shuffles']['shuffle_3002']
            prior_sources[source] = dict(original=original, shuffled_refit=shuffled['refit'],
                transfer_vs_original=shuffled['transfer_vs_original'], refit_vs_transfer=shuffled['refit_vs_transfer'])
        inputs = (dict(seeds=list(seeds), alpha=.1), raw, labels, folds, dict(manifest_file_sha256='a'*64),
                  dict(frozen=dict(sources=prior_sources)))
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            report, fitted = build_report(directory, *inputs)
            self.assertEqual(100, fitted)
            output = directory / 'audit.json'
            write_report(output, report)
            with (patch('experiments.replay_multiblock_patch_edges_20261213.load_inputs', return_value=inputs) as load,
                  patch('experiments.multiblock_edge_heads.fit_ridge', side_effect=AssertionError('Unexpected fit')),
                  patch('experiments.multiblock_patch_edge_scoring.fit_ridge', side_effect=AssertionError('Unexpected fit'))):
                args = SimpleNamespace(directory=directory)
                self.assertEqual(dict(report=str(output), heads_verified=100, fitted=0), run(args))
                load.assert_called_once_with(args, cache_only=True)
                write_report(output, report | {'alpha': .2})
                with self.assertRaisesRegex(ValueError, 'differ from the original report'):
                    run(args)
