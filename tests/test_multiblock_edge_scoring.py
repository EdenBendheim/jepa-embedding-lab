import unittest

import torch

from experiments.multiblock_color_readout import RGB_SOURCE
from experiments.multiblock_edge_panel import EDGE_SOURCE, VIEWS
from experiments.multiblock_edge_scoring import RGB_EDGES, control_readouts, score_readout_pair
from jepa_lab.analysis.spatial_evaluation import stratified_folds
from jepa_lab.ridge import RidgeConfig


class EdgeScoringTests(unittest.TestCase):
    def test_separates_transfer_from_refit_and_keeps_rgb_predictions_invariant(self):
        labels = torch.arange(10).repeat(5)
        folds = stratified_folds(labels)
        color = torch.zeros((len(labels), 24))
        edges = torch.cat((torch.nn.functional.one_hot(labels, 10), torch.zeros(len(labels), 14)), dim=1).float()
        features = control_readouts({
            f'{RGB_SOURCE}/original': color, f'{RGB_SOURCE}/{VIEWS[1]}': color.clone(),
            f'{EDGE_SOURCE}/original': edges, f'{EDGE_SOURCE}/{VIEWS[1]}': edges.roll(1, dims=0),
        })
        for name in (EDGE_SOURCE, RGB_EDGES):
            report, _ = score_readout_pair(features, name, labels, folds, RidgeConfig(.1))
            self.assertEqual((50, 0, 50), (report['original']['correct'],
                                           report['transfer_vs_original']['candidate_correct'],
                                           report['shuffled_refit']['correct']))
        _, predictions = score_readout_pair(features, RGB_SOURCE, labels, folds, RidgeConfig(.1))
        for values in predictions.values():
            torch.testing.assert_close(values, predictions['original'])

    def test_rejects_a_color_shift_in_the_patch_shuffle(self):
        values = torch.zeros(5, 24)
        panel = {f'{source}/{view}': values for source in (RGB_SOURCE, EDGE_SOURCE) for view in VIEWS}
        panel[f'{RGB_SOURCE}/{VIEWS[1]}'] = values + 1
        with self.assertRaisesRegex(ValueError, 'identical across'):
            control_readouts(panel)
