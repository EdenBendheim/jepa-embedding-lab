from types import SimpleNamespace
import unittest

import torch

from experiments.multiblock_color_readout import RGB_SOURCE, extract_color_readouts
from experiments.multiblock_edge_panel import EDGE_SOURCE, VIEWS, extend_edge_panel
from experiments.multiblock_quadrant_shuffle import shuffle_within_quadrants
from jepa_lab.embeddings import random_encoder
from jepa_lab.model import ModelConfig


class EdgePanelTests(unittest.TestCase):
    def test_reuses_original_features_and_preserves_regional_color(self):
        images = torch.randint(0, 256, (3, 3, 32, 32), dtype=torch.uint8,
                               generator=torch.Generator().manual_seed(9))
        labels, order, reads = [4, 1, 2], [2, 0, 1], []

        def read(indices):
            reads.extend(indices)
            return images[indices], torch.tensor([labels[index] for index in indices])

        data = SimpleNamespace(indices=range(3), labels=labels, read=read)
        model = random_encoder(ModelConfig(patch_dim=48, embedding_dim=8), 29)
        models = {'random': model}
        originals = {name: rows for name, rows in extract_color_readouts(
            data, order, models, batch_size=2).items() if name.endswith('/original')}
        reads.clear()
        panel = extend_edge_panel(data, order, models, originals, batch_size=2, shuffle_seed=3002)
        self.assertEqual(order, reads)
        self.assertEqual({f'{source}/{view}' for source in (RGB_SOURCE, EDGE_SOURCE, 'random') for view in VIEWS},
                         set(panel))
        self.assertIs(originals['random/original'], panel['random/original'])
        self.assertIs(panel[f'{RGB_SOURCE}/original'], panel[f'{RGB_SOURCE}/{VIEWS[1]}'])
        self.assertFalse(torch.equal(panel[f'{EDGE_SOURCE}/original'], panel[f'{EDGE_SOURCE}/{VIEWS[1]}']))
        self.assertFalse(torch.equal(panel['random/original'], panel[f'random/{VIEWS[1]}']))
        shuffled = shuffle_within_quadrants(images[order], order, seed=3002)
        def interior_histogram(rows):
            tiles = rows.to(torch.int32).reshape(3, 3, 8, 4, 8, 4).transpose(3, 4)
            return (tiles[..., 1:] - tiles[..., :-1]).abs().flatten(2).sort(dim=2).values
        torch.testing.assert_close(interior_histogram(images[order]), interior_histogram(shuffled), rtol=0, atol=0)

        different = originals | {f'{RGB_SOURCE}/original': originals[f'{RGB_SOURCE}/original'] + 1}
        with self.assertRaisesRegex(ValueError, 'verified control'):
            extend_edge_panel(data, order, models, different, batch_size=2, shuffle_seed=3002)
