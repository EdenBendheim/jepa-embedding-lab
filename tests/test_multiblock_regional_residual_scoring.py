import unittest

import torch

from experiments.multiblock_color_readout import RGB_SOURCE, VIEWS
from experiments.multiblock_regional_residual_scoring import compare_regional_residuals
from jepa_lab.analysis.spatial_evaluation import stratified_folds


class RegionalResidualScoringTests(unittest.TestCase):
    def setUp(self):
        self.labels = torch.arange(10).repeat(5)
        self.folds = stratified_folds(self.labels)
        no_signal = torch.zeros((len(self.labels), 10))
        class_signal = torch.nn.functional.one_hot(self.labels, 10).float()
        self.panel = {}
        for view in VIEWS:
            self.panel[f'{RGB_SOURCE}/{view}'] = torch.zeros((len(self.labels), 24))
            self.panel[f'29/random/{view}'] = no_signal
            self.panel[f'29/position_margin/{view}'] = no_signal
            self.panel[f'29/prediction_only/{view}'] = class_signal if view == 'original' else no_signal

    def score(self):
        return compare_regional_residuals(
            self.panel, self.labels, self.folds, (29,), projection_alpha=.01, classifier_alpha=.1)

    def test_combined_comparison_matches_same_seed_and_view(self):
        report = self.score()
        original = report['original']
        self.assertEqual(original['mean_accuracy']['prediction_only'], {'residual': 1, 'combined': 1})
        paired = original['combined_vs_matched_random']['29/prediction_only']
        self.assertEqual((paired['baseline_correct'], paired['candidate_correct']), (5, 50))
        self.assertEqual((paired['recovered'], paired['regressed']), (45, 0))
        self.assertEqual(report['mean_rgb']['mean_accuracy']['prediction_only']['combined'], .1)
        self.assertEqual(original['linear_to_quadratic_rgb']['predictions_changed'], 0)

    def test_missing_random_control_fails_before_scoring(self):
        del self.panel['29/random/mean_rgb']
        with self.assertRaisesRegex(ValueError, 'every declared encoder'):
            self.score()
