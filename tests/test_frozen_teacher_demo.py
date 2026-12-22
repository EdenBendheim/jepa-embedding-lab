import math
import unittest

import torch

from experiments.frozen_teacher_demo import demonstrate_learning


class FrozenTeacherDemoTests(unittest.TestCase):
    def test_disjoint_synthetic_evaluation_has_deterministic_seeds_and_finite_scores(self):
        torch.set_num_threads(1)
        rng = torch.get_rng_state()
        report = demonstrate_learning(29, steps=3)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(report, demonstrate_learning(29, steps=3))
        self.assertEqual(8, report['evaluation_rows'])
        self.assertGreater(report['evaluation_mask_seed'], 29 + 12)
        self.assertNotEqual(report['evaluation_data_seed'], 29)
        self.assertTrue(all(math.isfinite(score) for score in report['errors'].values()))
        self.assertGreater(report['errors']['teacher_drift'], 0)
        self.assertNotEqual(report['errors']['trained_vs_frozen_teacher'],
                            report['errors']['trained_vs_final_teacher'])
