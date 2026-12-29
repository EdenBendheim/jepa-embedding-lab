import unittest

import torch

from experiments.visible_layout_control import rotate_visible_layout
from jepa_lab.model import gather


class VisibleLayoutControlTests(unittest.TestCase):
    def test_moves_only_visible_patch_positions_and_preserves_complete_vectors(self):
        patches = torch.arange(24).reshape(2, 6, 2)
        saved = patches.clone()
        visible = torch.tensor([[0, 2, 5], [1, 3, 4]])
        actual = rotate_visible_layout(patches, visible, shift=1)
        self.assertTrue(torch.equal(patches, saved))
        self.assertTrue(torch.equal(gather(actual, visible), gather(saved, visible).roll(1, dims=1)))
        for row, shown in enumerate(visible.tolist()):
            with self.subTest(row=row):
                hidden = [i for i in range(patches.shape[1]) if i not in shown]
                self.assertTrue(torch.equal(actual[row, hidden], saved[row, hidden]))
                self.assertTrue((actual[row, shown] != saved[row, shown]).all())

    def test_refuses_noop_and_invalid_masks(self):
        patches = torch.zeros(1, 4, 2)
        for indices, shift in (([0, 2], 0), ([0, 2], 2), ([0, 2], True), ([1], 1), ([0, 0], 1)):
            with self.subTest(indices=indices, shift=shift), self.assertRaises(ValueError):
                rotate_visible_layout(patches, indices, shift=shift)
