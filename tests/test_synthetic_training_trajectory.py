from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from experiments.resume_demo import identical_state
from experiments.synthetic_training_trajectory import capture_trajectory
from jepa_lab.model import ModelConfig
from jepa_lab.train import train_smoke


class TrainingTrajectoryTests(unittest.TestCase):
    def test_every_milestone_matches_continuous_training_and_restores_rng(self):
        torch.set_num_threads(1)
        config = ModelConfig(rows=4, cols=4, embedding_dim=16, encoder_depth=1)
        initial_rng = torch.get_rng_state()
        states = capture_trajectory(config, seed=29, milestones=(1, 3, 5))
        self.assertTrue(torch.equal(initial_rng, torch.get_rng_state()))
        self.assertEqual([1, 3, 5], [state['step'] for state in states])
        with TemporaryDirectory() as directory, torch.random.fork_rng(devices=[]):
            for state in states:
                path = Path(directory) / 'continuous.pt'
                train_smoke(config=config, seed=29, steps=state['step'], checkpoint=path)
                reference = torch.load(path, weights_only=True, map_location='cpu')
                self.assertTrue(identical_state(reference, state), state['step'])

    def test_rejects_invalid_milestones_before_training(self):
        for steps in ((), (0,), (2, 2), (3, 1), (97,), (True,)):
            with self.subTest(steps=steps), self.assertRaisesRegex(ValueError, 'milestones'):
                capture_trajectory(ModelConfig(), seed=29, milestones=steps)
