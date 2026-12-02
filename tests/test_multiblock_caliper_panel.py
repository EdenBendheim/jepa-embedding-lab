from types import SimpleNamespace
import unittest

import torch

from experiments.multiblock_audit_masks import balanced_masks
from experiments.multiblock_caliper_panel import measure_caliper_panel, VIEWS
from jepa_lab.embeddings import random_encoder
from jepa_lab.model import ModelConfig


class CaliperPanelTest(unittest.TestCase):
    def test_all_views_share_pairs_and_read_each_fitting_row_once(self):
        torch.set_num_threads(1)
        model = random_encoder(ModelConfig(patch_dim=48, embedding_dim=8), 29)
        images = torch.full((4, 3, 32, 32), 100, dtype=torch.uint8)
        images[0, :, :16] = 110
        images[0, :, 16:] = 90
        images[3] = 255
        seen = []

        def read(rows):
            seen.extend(rows)
            return images[list(rows)], torch.tensor([i % 2 for i in rows])

        data = SimpleNamespace(indices=range(4), read=read)
        errors, balance = measure_caliper_panel(data, list(range(4)), {'29/random': model},
            balanced_masks(2601)[:1], batch_size=2, donor_count=1, cap=.05, width=.01,
            shuffle_seed=3002)
        self.assertEqual(seen, [0, 1, 2, 3])
        self.assertEqual(balance['support'].tolist(), [1, 1, 1, 0])
        self.assertEqual(set(errors), {f'29/random/{view}' for view in VIEWS})
        for matrix in errors.values():
            self.assertEqual(matrix.shape, (1, 4, 3))
            self.assertEqual(matrix[:, 3].count_nonzero().item(), 0)
        flat = errors['29/random/mean_rgb'][0, :3]
        torch.testing.assert_close(flat, flat[:, :1].expand_as(flat))
        original = errors['29/random/original'][0, 1]
        torch.testing.assert_close(original[0], original[1])
        self.assertNotAlmostEqual(original[0].item(), original[2].item())
