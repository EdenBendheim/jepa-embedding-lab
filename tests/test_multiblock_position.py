import unittest

import torch

from jepa_lab.variants.multiblock_position import block_position_terms


class BlockPositionTests(unittest.TestCase):
    def test_matches_the_same_offset_across_blocks_and_stops_teacher_gradients(self):
        predicted = torch.zeros(1, 2, 2, 1, requires_grad=True)
        teacher = torch.tensor([[[[0.], [2.]], [[2.], [0.]]]], requires_grad=True)
        terms = block_position_terms(predicted, teacher)
        self.assertAlmostEqual(float(terms['prediction_loss'].detach()), .75)
        self.assertAlmostEqual(float(terms['position_margin_loss'].detach()), .8, places=6)
        self.assertAlmostEqual(float(terms['position_distance_gap'].detach()), 0.)
        self.assertAlmostEqual(float(terms['loss'].detach()), .95, places=6)
        terms['loss'].backward()
        self.assertIsNone(teacher.grad)
        self.assertGreater(float(predicted.grad.abs().sum()), 0)

    def test_negatives_wrap_within_each_image(self):
        targets = torch.tensor([0., 2., 4., 10., 12., 14.]).reshape(2, 3, 1, 1)
        good = block_position_terms(targets, targets)
        bad = block_position_terms(targets.roll(-1, dims=1), targets)
        self.assertEqual(float(good['position_margin_loss']), 0.)
        self.assertAlmostEqual(float(good['position_distance_gap']), (1.5+1.5+3.5)/3, places=6)
        self.assertLess(float(bad['position_distance_gap']), 0.)

    def test_requires_multiple_aligned_blocks(self):
        for predictions, targets in [(torch.zeros(2, 1, 4, 8), torch.zeros(2, 1, 4, 8)),
                                     (torch.zeros(2, 2, 4, 8), torch.zeros(2, 2, 2, 8))]:
            with self.subTest(shape=predictions.shape), self.assertRaises(ValueError):
                block_position_terms(predictions, targets)
