import unittest

import torch

from experiments.multiblock_edge_augmentation import compare_edge_augmentation
from experiments.multiblock_edge_comparison import compare_frozen_edges
from experiments.multiblock_edge_panel import EDGE_SOURCE, VIEWS
from experiments.multiblock_edge_scoring import RGB_EDGES
from test_multiblock_edge_comparison import edge_fixture


class EdgeAugmentationTests(unittest.TestCase):
    def test_reports_incremental_accuracy_against_both_controls(self):
        panel, labels, folds = edge_fixture()
        for view in VIEWS:
            panel[f'{EDGE_SOURCE}/{view}'] = torch.zeros_like(panel[f'{EDGE_SOURCE}/{view}'])
        _, predictions = compare_frozen_edges(panel, labels, folds, (29,), alpha=.1)
        reports = compare_edge_augmentation(panel, predictions[RGB_EDGES], labels, folds, (29,), alpha=.1)
        for view in ('original', 'shuffled_transfer', 'shuffled_refit'):
            result = reports['comparisons'][view]
            self.assertEqual(45, result['augmented_vs_rgb_edges']['29/prediction_only']['recovered'])
            self.assertEqual(0, result['augmented_vs_rgb_edges']['29/random']['predictions_changed'])
            self.assertEqual(45, result['trained_vs_matched_random']['29/prediction_only']['recovered'])
        self.assertEqual(580,
                         reports['sources'][f'{RGB_EDGES}/29/prediction_only']['original']['classifier_weight_parameters'])
