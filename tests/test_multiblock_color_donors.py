import unittest

import torch

from experiments.multiblock_color_donors import select_donors


class ColorDonorTests(unittest.TestCase):
    def test_near_and_far_exclude_self_even_with_tied_colors(self):
        rgb = torch.tensor([[0., 0., 0.], [0., 0., 0.], [.25, 0., 0.],
                            [.75, 0., 0.], [1., 0., 0.]])
        groups, distances = select_donors(rgb, count=2, seed=11)
        self.assertEqual(groups['near'][0].tolist(), [1, 2])
        self.assertEqual(groups['far'][0].tolist(), [3, 4])
        self.assertEqual(distances['near'][0].tolist(), [0., .25])
        self.assertEqual(distances['far'][0].tolist(), [.75, 1.])
        for name, offsets in groups.items():
            for row, donors in enumerate(offsets.tolist()):
                with self.subTest(group=name, row=row):
                    self.assertEqual(len(set(donors)), 2)
                    self.assertNotIn(row, donors)
        again, _ = select_donors(rgb, count=2, seed=11)
        self.assertTrue(torch.equal(groups['random'], again['random']))

    def test_rejects_invalid_color_bounds_and_overlapping_extremes(self):
        for rgb, count in [(torch.zeros(4, 3), 2), (torch.zeros(6, 4), 1),
                           (torch.full((6, 3), -1.), 1), (torch.full((6, 3), float('nan')), 1)]:
            with self.subTest(shape=rgb.shape, count=count), self.assertRaises(ValueError):
                select_donors(rgb, count=count, seed=11)
