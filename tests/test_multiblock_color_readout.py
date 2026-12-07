from types import SimpleNamespace
import unittest

import torch

from experiments.multiblock_color_readout import (
    RGB_SOURCE, VIEWS, extract_color_readouts, patch_views, regional_rgb_views,
)
from jepa_lab.analysis.spatial_embeddings import paired_embeddings
from jepa_lab.embeddings import random_encoder
from jepa_lab.model import ModelConfig


class ColorReadoutTest(unittest.TestCase):
    def test_quadrant_means_preserve_each_channel_without_uint8_rounding(self):
        images = torch.zeros(1, 3, 32, 32, dtype=torch.uint8)
        for row in range(2):
            for col in range(2):
                start = 10 + 20 * (row * 2 + col)
                images[0, :, 16 * row:16 * row + 16, 16 * col:16 * col + 16] = (
                    torch.arange(start, start + 3).view(3, 1, 1))
        images[0, :, 0, 0] += 1
        views = patch_views(images)
        original = views['original'].reshape(1, 2, 4, 2, 4, 3, 16)
        regional = views['quadrant_mean'].reshape_as(original)
        target = original.double().mean(dim=(2, 4, 6), keepdim=True)
        torch.testing.assert_close(regional.double(), target.expand_as(regional), atol=1e-7, rtol=0)
        self.assertTrue(torch.equal(regional[:, :, :1, :, :1, :, :1].expand_as(regional), regional))
        def channel_means(patches):
            return patches.reshape(1, 64, 3, 16).mean(dim=(1, 3))
        torch.testing.assert_close(channel_means(views['mean_rgb']), channel_means(views['original']))
        rgb_control = regional_rgb_views(images)
        original_rgb = rgb_control['original'].reshape(4, 6)
        flat_rgb = rgb_control['quadrant_mean'].reshape(4, 6)
        self.assertTrue(torch.equal(flat_rgb[:, :3], original_rgb[:, :3]))
        self.assertEqual(flat_rgb[:, 3:].count_nonzero().item(), 0)

    def test_extraction_reads_once_and_preserves_original_quadrant_readout(self):
        torch.set_num_threads(1)
        images = torch.randint(0, 256, (3, 3, 32, 32), dtype=torch.uint8,
                               generator=torch.Generator().manual_seed(9))
        labels = [4, 1, 2]
        reads = []

        def read(indices):
            reads.extend(indices)
            return images[indices], torch.tensor([labels[i] for i in indices])

        data = SimpleNamespace(indices=range(3), labels=labels, read=read)
        model = random_encoder(ModelConfig(patch_dim=48, embedding_dim=8), 29)
        panel = extract_color_readouts(data, [2, 0, 1], {'random': model}, batch_size=2)
        self.assertEqual(reads, [2, 0, 1])
        self.assertEqual(set(panel), {f'{name}/{view}' for name in (RGB_SOURCE, 'random') for view in VIEWS})
        original = paired_embeddings(model, images[[2, 0, 1]], [2, 0, 1])['quadrants']
        torch.testing.assert_close(panel['random/original'], original)
        self.assertFalse(torch.equal(panel['random/original'], panel['random/mean_rgb']))
        self.assertFalse(model.training)
