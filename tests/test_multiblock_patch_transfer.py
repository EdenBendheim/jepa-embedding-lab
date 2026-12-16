import unittest

import torch

from experiments.multiblock_patch_edge_scoring import RGB_INTERIOR
from experiments.run_multiblock_patch_transfer_20261215 import compare_additions


class PatchTransferTests(unittest.TestCase):
    def test_pairs_additions_with_their_own_random_seed_and_shared_baseline(self):
        labels = torch.tensor([0, 1, 2, 3])
        baseline = torch.tensor([0, 0, 2, 1])
        predictions = {
            RGB_INTERIOR: baseline,
            '29/prediction_only': torch.tensor([0, 1, 0, 3]),
            '29/position_margin': torch.tensor([0, 1, 2, 1]),
            '29/random': torch.tensor([0, 0, 2, 3]),
            '31/prediction_only': torch.tensor([0, 1, 2, 3]),
            '31/position_margin': torch.tensor([0, 1, 2, 0]),
            '31/random': torch.tensor([1, 1, 0, 3]),
        }
        report = compare_additions(labels, predictions, [29, 31])
        pair = report['vs_within_patch']['29/prediction_only']
        self.assertEqual((2, 1), (pair['recovered'], pair['regressed']))
        pair = report['vs_matched_random']['31/prediction_only']
        self.assertEqual((2, 4), (pair['baseline_correct'], pair['candidate_correct']))
        self.assertEqual({'prediction_only': .875, 'position_margin': .75, 'random': .625},
                         report['mean_accuracy'])
