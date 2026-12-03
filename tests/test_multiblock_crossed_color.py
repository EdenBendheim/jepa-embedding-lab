from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from experiments.multiblock_crossed_color import CELLS, measure_crossed_panel, summarize_crossed_errors
from jepa_lab.embeddings import random_encoder
from jepa_lab.model import ModelConfig


class CrossedColorTest(unittest.TestCase):
    def test_swaps_teacher_and_predictor_independently_on_the_same_rows(self):
        images = torch.full((4, 3, 32, 32), 100, dtype=torch.uint8)
        images[0, :, :16] = 110
        images[0, :, 16:] = 90
        images[3] = 255
        seen = []
        model = random_encoder(ModelConfig(patch_dim=48, embedding_dim=8), 29)

        def read(indices):
            seen.extend(indices)
            return images[indices], None

        def forward(_, batch, masks, *, predictor_grouping):
            # Tag the only textured image. Every other row, and every flat
            # row on the matching panel, returns the same two scalars.
            textured = (batch.amax(dim=(1, 2)) - batch.amin(dim=(1, 2)) > .1)
            marker = textured.double().reshape(-1, 1, 1, 1)
            return 4 * marker, marker

        data = SimpleNamespace(indices=range(4), read=read)
        with patch('experiments.multiblock_crossed_color.multi_block_forward', side_effect=forward) as call:
            errors, match = measure_crossed_panel(data, list(range(4)), {'29/random': model}, [object()],
                                    batch_size=4, donor_count=1, cap=.05, width=.01)
        self.assertEqual(seen, [0, 1, 2, 3])
        self.assertEqual(call.call_count, 2)
        self.assertEqual(match['support'].tolist(), [1, 1, 1, 0])
        expected = ([2.5, 3.5, 3.5], [3.5, 3.5, 3.5], [.5, 0., 0.], [0., 0., 0.])
        for cell, row in zip(CELLS, expected, strict=True):
            matrix = errors[f'29/random/{cell}']
            self.assertEqual(matrix[0, 0].tolist(), row)
            self.assertEqual(matrix[0, 3].count_nonzero(), 0)
        self.assertEqual(errors['29/random/mean_rgb/original'][0, 1].tolist(), [0., 0., .5])

    def test_interaction_pairs_the_four_cells_before_taking_the_sign(self):
        errors = {}
        for cell, far in zip(CELLS, [(8., 4.), (4., 2.), (6., 4.), (2., 4.)], strict=True):
            errors[f'29/random/{cell}'] = torch.tensor([[[0., 0., far[0]], [0., 0., 0.],
                                                         [0., 0., far[1]]]], dtype=torch.float64)
        supported = torch.tensor([True, False, True])
        report = summarize_crossed_errors(errors, supported)
        effects = report['seed_scores']['29/random']['effects']
        self.assertEqual(effects['teacher_at_original_predictor']['mean'], 3.)
        self.assertEqual(effects['teacher_at_flat_predictor']['mean'], 2.)
        self.assertEqual(effects['interaction'], dict(mean=1., fraction_positive=.5))
        errors['29/random/original/original'][0, 1, 0] = 1
        with self.assertRaisesRegex(ValueError, 'Unsupported rows'):
            summarize_crossed_errors(errors, supported)
