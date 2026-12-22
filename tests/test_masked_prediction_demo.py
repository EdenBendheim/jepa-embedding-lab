import unittest

import torch

from experiments.masked_prediction_demo import demonstrate


class MaskedPredictionDemoTests(unittest.TestCase):
    def test_hidden_intervention_changes_the_teacher_and_preserves_prediction(self):
        torch.set_num_threads(1)
        rng_before = torch.get_rng_state()
        report = demonstrate(29)
        self.assertTrue(torch.equal(rng_before, torch.get_rng_state()))
        self.assertEqual(report, demonstrate(29))
        self.assertEqual([1, 4, 16], report['prediction_shape'])
        self.assertEqual(report['prediction_shape'], report['teacher_shape'])
        self.assertEqual(4, report['mask'].count('T'))
        targets = report['interventions']['target_patches']
        self.assertEqual(0, targets['predictor_max_change'])
        self.assertGreater(targets['teacher_max_change'], 0)
        self.assertGreater(report['interventions']['visible_patch']['predictor_max_change'], 0)
