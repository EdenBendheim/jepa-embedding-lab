import unittest

import torch

from experiments.multiblock_color_readout import RGB_SOURCE
from experiments.multiblock_edge_comparison import compare_frozen_edges
from experiments.multiblock_edge_panel import EDGE_SOURCE, VIEWS
from jepa_lab.analysis.spatial_evaluation import stratified_folds


def edge_fixture():
    labels = torch.arange(10).repeat(5)
    signal = torch.nn.functional.one_hot(labels, 10).float()
    panel = {}
    for view in VIEWS:
        panel[f'{RGB_SOURCE}/{view}'] = torch.zeros((len(labels), 24))
        panel[f'{EDGE_SOURCE}/{view}'] = torch.cat((signal, torch.zeros((len(labels), 14))), dim=1)
        panel[f'29/random/{view}'] = torch.zeros_like(signal)
        panel[f'29/prediction_only/{view}'] = signal
        panel[f'29/position_margin/{view}'] = signal.roll(1, dims=0)
    return panel, labels, stratified_folds(labels)


class FrozenEdgeComparisonTests(unittest.TestCase):
    def test_training_gap_is_separate_from_gain_over_the_edge_control(self):
        panel, labels, folds = edge_fixture()
        report, _ = compare_frozen_edges(panel, labels, folds, (29,), alpha=.1)
        for view in ('original', 'shuffled_transfer', 'shuffled_refit'):
            result = report['comparisons'][view]
            self.assertEqual(45, result['trained_vs_matched_random']['29/prediction_only']['recovered'])
            self.assertEqual(0, result['encoder_vs_rgb_edges']['29/prediction_only']['accuracy_delta'])
            self.assertEqual(45, result['low_level_vs_rgb'][EDGE_SOURCE]['recovered'])
        del panel[f'29/random/{VIEWS[1]}']
        with self.assertRaisesRegex(ValueError, 'all matched encoder views'):
            compare_frozen_edges(panel, labels, folds, (29,), alpha=.1)
