import unittest

import torch

from experiments.multiblock_color_readout import RGB_SOURCE, extract_color_readouts
from experiments.multiblock_edge_confirmation_features import confirmation_inputs, extract_confirmation_features
from experiments.multiblock_edge_panel import EDGE_SOURCE
from experiments.multiblock_edge_scoring import RGB_EDGES
from jepa_lab.embeddings import random_encoder
from jepa_lab.model import ModelConfig
from types import SimpleNamespace


class EdgeConfirmationFeaturesTests(unittest.TestCase):
    def test_matches_original_encoder_transform_and_preserves_requested_order(self):
        images = torch.randint(0, 256, (3, 3, 32, 32), dtype=torch.uint8,
                               generator=torch.Generator().manual_seed(61))
        labels, order, reads = [3, 5, 1], [2, 0, 1], []
        def read(indices):
            reads.extend(indices)
            return images[indices], torch.tensor([labels[index] for index in indices])

        models = {'random': random_encoder(ModelConfig(patch_dim=48, embedding_dim=8), 29)}
        panel = extract_confirmation_features(read, order, models, labels, batch_size=2)
        self.assertEqual(order, reads)
        data = SimpleNamespace(indices=range(3), labels=labels, read=read)
        previous = extract_color_readouts(data, order, models, batch_size=2)
        for source in (RGB_SOURCE, 'random'):
            torch.testing.assert_close(panel[source], previous[f'{source}/original'], rtol=0, atol=0)
        features = confirmation_inputs(panel, models)
        torch.testing.assert_close(features[RGB_EDGES], torch.cat((panel[RGB_SOURCE], panel[EDGE_SOURCE]), 1))
        self.assertEqual((3, 80), features[f'{RGB_EDGES}/random'].shape)
        with self.assertRaisesRegex(ValueError, 'authorized row order'):
            extract_confirmation_features(read, order, models, [1, 2, 3], batch_size=2)
