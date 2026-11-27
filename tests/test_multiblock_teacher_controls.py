import unittest

import torch

from experiments.multiblock_teacher_controls import teacher_contrasts, teacher_errors


class TeacherControlTests(unittest.TestCase):
    def test_crossing_uses_all_other_images_and_preserves_patch_offsets(self):
        targets = torch.tensor([[[[0.], [1.]], [[2.], [3.]]],
                                [[[4.], [5.]], [[6.], [7.]]]])
        errors = teacher_errors(targets, targets)
        self.assertEqual(errors, dict(same_image_same_block=0., same_image_next_block=1.5,
                                      other_image_same_block=3.5, other_image_next_block=3.5))
        self.assertEqual(teacher_contrasts(errors), dict(image_gap=3.5, block_gap=1.5, interaction=-1.5))

    def test_image_order_changes_neither_off_diagonal_average_nor_matching(self):
        targets = torch.arange(24, dtype=torch.float32).reshape(3, 2, 2, 2)
        predictions = targets + 1.
        self.assertEqual(teacher_errors(predictions, targets), teacher_errors(predictions[[2, 0, 1]], targets[[2, 0, 1]]))

    def test_rejects_ambiguous_or_nonfinite_pairs(self):
        target = torch.zeros(2, 2, 4, 8)
        for invalid in (target[:1], target[:, :1], target[:, :, :2], target.double(), target + float('nan')):
            with self.subTest(shape=invalid.shape), self.assertRaises(ValueError):
                teacher_errors(invalid, target)
