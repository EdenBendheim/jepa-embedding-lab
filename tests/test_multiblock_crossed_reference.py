import unittest

import torch

from experiments.run_multiblock_crossed_20261202 import verify_reference
from jepa_lab.analysis.spatial_cache import tensor_sha


class CrossedReferenceTest(unittest.TestCase):
    def test_diagonal_checks_all_positions_and_donor_order(self):
        errors = {
            '29/random/original/original': torch.ones(1, 2, 3),
            '29/random/mean_rgb/mean_rgb': torch.zeros(1, 2, 3),
            '29/random/original/mean_rgb': torch.full((1, 2, 3), 2.),
        }
        matching = dict(support=torch.ones(2), offsets=torch.tensor([[[1., 0.]], [[0., 1.]]]))
        protocol = {
            'matching_sha256': {key: tensor_sha(value) for key, value in matching.items()},
            'diagonal_sha256': {'29/random/original': tensor_sha(errors['29/random/original/original']),
                                '29/random/mean_rgb': tensor_sha(errors['29/random/mean_rgb/mean_rgb'])},
        }
        verify_reference(protocol, errors, matching)
        matrix = errors['29/random/original/original']
        matrix[0, 0, 0] = .5
        matrix[0, 1, 0] = 1.5  # Equal aggregate and changed loss on each row.
        with self.assertRaisesRegex(ValueError, 'Diagonal losses'):
            verify_reference(protocol, errors, matching)
        with self.assertRaisesRegex(ValueError, 'donor offsets'):
            verify_reference(protocol, errors, dict(matching, offsets=matching['offsets'].flip(-1)))
