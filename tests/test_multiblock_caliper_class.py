import unittest

import torch

from experiments.multiblock_caliper_class import summarize_by_anchor_class
from experiments.multiblock_caliper_panel import VIEWS


class CaliperClassTest(unittest.TestCase):
    def test_macro_weights_supported_classes_equally(self):
        balance = dict(support=torch.tensor([1, 0, 1, 1]), labels=torch.tensor([0, 1, 2, 0]))
        matrix = torch.tensor([[0., 0., 1.], [0., 0., 5.], [0., 0., 3.]])
        report = summarize_by_anchor_class({'29/random': {view: matrix for view in VIEWS}}, balance)
        self.assertEqual(report['represented_classes'], [0, 2])
        original = report['seed_scores']['29/random']['original']
        self.assertEqual(original['per_class'], {'0': 2, '2': 5})
        self.assertEqual(original['macro_mean'], 3.5)
        self.assertEqual(report['arm_macro_far_minus_near']['random']['original'], 3.5)
