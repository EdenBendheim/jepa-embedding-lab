import unittest

import torch

from experiments.run_multiblock_head_ablation_20261221 import masked_encoder_logits
from jepa_lab.ridge import RidgeConfig, fit_ridge


class MaskedHeadTests(unittest.TestCase):
    def test_masking_uses_joint_normalization_bias_and_only_low_level_weights(self):
        rows = torch.randn(20, 7, generator=torch.Generator().manual_seed(29)) + 10
        labels = torch.arange(10).repeat(2)
        head = fit_ridge(rows, labels, RidgeConfig(.1))
        replaced = torch.cat((rows[:, :3], head.mean[3:].expand(len(rows), -1)), dim=1)
        torch.testing.assert_close(masked_encoder_logits(head, rows[:, :3]), head.logits(replaced))
        with self.assertRaises(ValueError):
            masked_encoder_logits(head, rows)
