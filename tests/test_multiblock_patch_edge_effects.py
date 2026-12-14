import unittest

from experiments.multiblock_patch_edge_effects import summarize_patch_effects
from experiments.multiblock_patch_edge_scoring import RGB_BOUNDARY, score_patch_readouts
from test_multiblock_patch_edge_scoring import patch_fixture


class PatchEdgeEffectTests(unittest.TestCase):
    def test_cross_shuffle_spread_keeps_paired_net_counts_and_separates_refits(self):
        features, labels, folds, seeds = patch_fixture()
        _, predictions = score_patch_readouts(features, labels, folds, seeds, alpha=.1)
        evidence = summarize_patch_effects(labels, predictions, seeds)
        metric = 'boundary_vs_rgb'
        self.assertEqual(dict(min_net=-5, max_net=-5, mean_accuracy_delta=-.1),
                         evidence['across_shuffle_effects']['transfer'][metric])
        self.assertEqual(dict(min_net=45, max_net=45, mean_accuracy_delta=.9),
                         evidence['across_shuffle_effects']['refit'][metric])
        self.assertEqual(dict(min_net=-50, max_net=-50, mean_accuracy_delta=-1),
                         evidence['original_head_transfer_change'][RGB_BOUNDARY])
        self.assertEqual(45, evidence['original'][metric]['recovered'])
        self.assertEqual(3, len(evidence['shuffled']['refit']))
