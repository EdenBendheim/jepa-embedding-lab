import unittest

import torch

from experiments.multiblock_teacher_views import content_views, half_grid_relabel
from jepa_lab.cifar10 import patchify_rgb


class TeacherViewTests(unittest.TestCase):
    def test_flat_rgb_keeps_per_image_channel_means_only(self):
        images = torch.zeros(2, 3, 32, 32, dtype=torch.uint8)
        images[0, 0, :16] = 255
        images[1, 1] = 255
        views = content_views(images)
        self.assertTrue(torch.equal(views['original'], patchify_rgb(images)))
        expected = torch.tensor([[0., -1., -1.], [-1., 1., -1.]])
        flat = views['mean_rgb'].reshape(2, 64, 3, 16)
        self.assertTrue(torch.equal(flat, expected[:, None, :, None].expand_as(flat)))
        self.assertEqual(0, torch.count_nonzero(views['neutral']))

    def test_relabel_moves_patch_identity_bijectively_and_only_within_rows(self):
        patches = torch.arange(64).reshape(1, 64, 1)
        moved, mapping = half_grid_relabel(patches)
        self.assertTrue(torch.equal(moved[:, mapping], patches))
        self.assertTrue(torch.equal(mapping.div(8, rounding_mode='floor'), torch.arange(64) // 8))
        self.assertTrue((mapping != torch.arange(64)).all())
        self.assertEqual([4, 5, 6, 7, 0, 1, 2, 3], mapping[:8].tolist())
