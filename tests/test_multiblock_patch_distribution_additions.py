import unittest

import torch

from experiments.run_multiblock_patch_distribution_additions_20261216 import gain_changes, original_head_predictions
from jepa_lab.ridge import RidgeConfig, fit_ridge


class PatchDistributionAdditionTests(unittest.TestCase):
    def test_transfer_applies_original_head_to_each_held_row_without_refitting(self):
        labels = torch.arange(10).repeat(2)
        folds = torch.arange(2).repeat_interleave(10)
        original = torch.eye(10).repeat(2, 1)
        moved = torch.roll(original, shifts=1, dims=1)
        features = {'arm/original': original, 'arm/shuffled': moved}
        calls = []

        def head(key, fold, fitting, fitting_labels, config):
            calls.append((key, fold))
            torch.testing.assert_close(fitting, original[folds != fold])
            return fit_ridge(fitting, fitting_labels, config)

        predictions, _ = original_head_predictions(
            features, 'arm', ('original', 'shuffled'), labels, folds, RidgeConfig(.1), head)

        self.assertEqual([('arm/original', 0), ('arm/original', 1)], calls)
        self.assertTrue(torch.equal(labels, predictions['original']))
        self.assertTrue(torch.equal((labels + 1) % 10, predictions['shuffled']))

    def test_gain_change_subtracts_previous_gain_for_each_matched_arm(self):
        before = {f'{seed}/{arm}': {'accuracy_delta': value}
                  for seed, value in ((29, .125), (31, 0))
                  for arm in ('prediction_only', 'position_margin', 'random')}
        after = before | {'29/prediction_only': {'accuracy_delta': -.125},
                          '31/position_margin': {'accuracy_delta': .125}}
        self.assertEqual({'prediction_only': -.125, 'position_margin': .0625, 'random': 0},
                         gain_changes(before, after, [29, 31]))
