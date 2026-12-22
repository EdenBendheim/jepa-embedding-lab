import unittest

import torch

from experiments.resume_demo import demonstrate_resume, identical_state


class ResumeDemoTests(unittest.TestCase):
    def test_resume_matches_checkpoint_and_history_after_an_uneven_split(self):
        torch.set_num_threads(1)
        rng = torch.get_rng_state()
        report = demonstrate_resume(29, steps=4, split_at=1)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(1, report['resumed_from'])
        self.assertTrue(report['exact_resume'])
        self.assertTrue(all(report['checks'].values()))
        with self.assertRaises(ValueError):
            demonstrate_resume(29, steps=4, split_at=4)

    def test_nested_optimizer_check_requires_type_and_tensor_equality(self):
        state = {'step': 2, 'momentum': [torch.tensor([1., 2.])]}
        self.assertTrue(identical_state(state, {'step': 2, 'momentum': [torch.tensor([1., 2.])]}))
        self.assertFalse(identical_state(state, {'step': 2, 'momentum': [torch.tensor([1., 3.])]}))
        self.assertFalse(identical_state(state, {'step': 2, 'momentum': [torch.tensor([1, 2])]}))
