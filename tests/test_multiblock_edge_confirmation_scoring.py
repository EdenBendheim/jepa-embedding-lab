import unittest

import torch

from experiments.multiblock_color_readout import RGB_SOURCE
from experiments.multiblock_edge_confirmation_features import confirmation_inputs
from experiments.multiblock_edge_confirmation_scoring import score_confirmation_heads
from experiments.multiblock_edge_panel import EDGE_SOURCE
from experiments.multiblock_edge_scoring import RGB_EDGES


class SyntheticHead:
    def __init__(self, predictions):
        self.predictions = predictions

    def logits(self, values):
        return torch.nn.functional.one_hot(self.predictions, 10).float()


class EdgeConfirmationScoringTests(unittest.TestCase):
    def test_primary_pair_and_seed_matched_augmentation_use_the_same_rows(self):
        labels = torch.arange(10).repeat(2)
        rgb = torch.zeros((len(labels), 24))
        sources = ['29/prediction_only', '29/position_margin', '29/random']
        features = confirmation_inputs({RGB_SOURCE: rgb, EDGE_SOURCE: rgb} |
            {source: rgb[:, :8] for source in sources}, sources)
        wrong = (labels + 1) % 10
        low_level = torch.cat((labels[:15], wrong[15:]))
        heads = {name: SyntheticHead(wrong) for name in features}
        heads[RGB_EDGES] = SyntheticHead(low_level)
        heads['29/prediction_only'] = SyntheticHead(labels)
        heads[f'{RGB_EDGES}/29/prediction_only'] = SyntheticHead(labels)
        heads[f'{RGB_EDGES}/29/random'] = SyntheticHead(low_level)
        result = score_confirmation_heads(features, labels, heads, (29,))
        primary = result['primary_rgb_edges_vs_rgb']
        self.assertEqual((0, 15, 15, 0), tuple(primary[field] for field in
                         ('baseline_correct', 'candidate_correct', 'recovered', 'regressed')))
        self.assertEqual(5, result['augmented_vs_rgb_edges']['29/prediction_only']['recovered'])
        self.assertEqual(5, result['matched_random']['29/prediction_only']['augmented']['recovered'])
        del heads[f'{RGB_EDGES}/29/random']
        with self.assertRaisesRegex(ValueError, 'same declared comparison'):
            score_confirmation_heads(features, labels, heads, (29,))
