import unittest

import torch

from experiments.multiblock_color_readout import RGB_SOURCE
from experiments.multiblock_edge_panel import EDGE_SOURCE
from experiments.multiblock_patch_edge_panel import BOUNDARY, INTERIOR, view_names
from experiments.multiblock_patch_edge_scoring import RGB_BOUNDARY, RGB_INTERIOR, patch_readout_features, score_patch_readouts
from jepa_lab.analysis.spatial_evaluation import stratified_folds


def patch_fixture():
    labels = torch.arange(10).repeat(5)
    seeds = (3002, 3003, 3004)
    signal = torch.nn.functional.one_hot(labels, 10).float()
    panel = {}
    for shift, view in enumerate(view_names(seeds)):
        panel[f'{RGB_SOURCE}/{view}'] = torch.zeros(50, 24)
        panel[f'{INTERIOR}/{view}'] = torch.zeros(50, 24)
        panel[f'{BOUNDARY}/{view}'] = torch.cat((signal.roll(shift, dims=0), torch.zeros(50, 14)), dim=1)
        panel[f'{EDGE_SOURCE}/{view}'] = panel[f'{BOUNDARY}/{view}']
    return patch_readout_features(panel, seeds), labels, stratified_folds(labels), seeds


class PatchEdgeScoringTests(unittest.TestCase):
    def test_keeps_original_head_fixed_on_all_shuffles_and_refits_separately(self):
        features, labels, folds, seeds = patch_fixture()
        output, predictions = score_patch_readouts(features, labels, folds, seeds, alpha=.1)
        row = output[RGB_BOUNDARY]
        self.assertEqual(50, row['original']['correct'])
        for view in view_names(seeds)[1:]:
            self.assertEqual(0, row['shuffles'][view]['transfer_vs_original']['candidate_correct'])
            self.assertEqual(50, row['shuffles'][view]['refit']['correct'])
            self.assertTrue(torch.equal(predictions[RGB_INTERIOR]['original'], predictions[RGB_INTERIOR][view]['refit']))
