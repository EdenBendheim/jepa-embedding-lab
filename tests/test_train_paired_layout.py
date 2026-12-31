import unittest

import torch

from experiments.resume_demo import identical_state
from experiments.train_paired_layout import CONFIG, train_paired_layout
from jepa_lab.model import JEPA


class TrainPairedLayoutTests(unittest.TestCase):
    def test_repeatable_training_changes_student_and_teacher_without_advancing_caller_rng(self):
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(29)
            initial = JEPA(CONFIG)
        rng = torch.random.get_rng_state()
        first = train_paired_layout(29, steps=3)
        second = train_paired_layout(29, steps=3)
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertTrue(identical_state(first.state_dict(), second.state_dict()))
        self.assertFalse(identical_state(initial.context_encoder.state_dict(), first.context_encoder.state_dict()))
        self.assertFalse(identical_state(initial.target_encoder.state_dict(), first.target_encoder.state_dict()))
        self.assertFalse(first.training)
        self.assertTrue(all(not parameter.requires_grad for parameter in first.target_encoder.parameters()))

    def test_bounds_hold_before_training(self):
        for seed, steps in ((-1, 1), (True, 1), (29, 0), (29, 97), (29, True)):
            with self.subTest(seed=seed, steps=steps), self.assertRaises(ValueError):
                train_paired_layout(seed, steps=steps)
