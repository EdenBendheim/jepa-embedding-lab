import unittest

import torch

from experiments.multiblock_color_readout import RGB_SOURCE, VIEWS
from experiments.multiblock_color_readout_scoring import ARMS, compare_color_readouts, score_color_views
from jepa_lab.analysis.spatial_evaluation import stratified_folds
from jepa_lab.ridge import RidgeConfig


class ColorReadoutScoringTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.labels = torch.arange(10).repeat(3)
        self.folds = stratified_folds(self.labels, folds=3)
        original = torch.nn.functional.one_hot(self.labels, 10).float()
        self.features = dict(original=original, quadrant_mean=original.roll(1, dims=1),
                             mean_rgb=torch.zeros_like(original))

    def test_feature_coordinate_shift_changes_transfer_but_keeps_same_view_readout(self):
        result, matching = score_color_views(self.features, self.labels, self.folds, RidgeConfig(.1))
        self.assertEqual(result['original']['accuracy'], 1)
        self.assertEqual(result['transfer']['quadrant_mean']['candidate_correct'], 0)
        self.assertEqual(result['transfer']['quadrant_mean']['regressed'], len(self.labels))
        self.assertEqual(result['refitted']['quadrant_mean']['score']['accuracy'], 1)
        torch.testing.assert_close(matching['quadrant_mean'], self.labels)
        self.assertEqual(result['refitted']['mean_rgb']['score']['accuracy'], .1)

    def test_compares_same_view_against_both_baselines(self):
        panel = {f'{name}/{view}': self.features[view]
                 for name in (RGB_SOURCE, *(f'29/{arm}' for arm in ARMS)) for view in VIEWS}
        result = compare_color_readouts(panel, self.labels, self.folds, [29], alpha=.1)
        for arm in ARMS[:2]:
            comparisons = result['same_view_paired'][f'29/{arm}']['quadrant_mean']
            self.assertEqual(comparisons['vs_random']['accuracy_delta'], 0)
            self.assertEqual(comparisons['vs_rgb']['accuracy_delta'], 0)
            self.assertEqual(result['mean_accuracy'][arm]['quadrant_mean'],
                             dict(original_head=0, same_view_head=1))
        with self.assertRaisesRegex(ValueError, 'declared sources'):
            compare_color_readouts({}, self.labels, self.folds, [29], alpha=.1)
