import unittest

import torch

from experiments.paired_layout_data import VISIBLE, HIDDEN
from experiments.run_paired_layout_20261230 import (
    evaluate_seed, matched_brightness, pair_losses, paired_panel,
    shared_prediction_floor, swap_visible_pair_members,
)


class PairedLayoutEvaluationTests(unittest.TestCase):
    def test_swap_changes_visible_placement_with_equal_brightness_and_fixed_hidden_pixels(self):
        images = paired_panel(pairs=5, seed=29)
        other = swap_visible_pair_members(images)
        torch.testing.assert_close(other[:, :, VISIBLE, :], images.flip(1)[:, :, VISIBLE, :])
        self.assertTrue(torch.equal(other[:, :, HIDDEN, :], images[:, :, HIDDEN, :]))
        values = matched_brightness(images).reshape(-1, 2)
        self.assertTrue(torch.equal(values[:, 0], values[:, 1]))
        self.assertTrue(torch.equal(matched_brightness(images), matched_brightness(other)))

    def test_midpoint_is_an_attainable_lower_bound_for_each_shared_prediction(self):
        targets = torch.tensor([[[0., 3.]], [[.5, -4.]], [[-1., 0.]], [[1., 2.]]])
        floor = shared_prediction_floor(targets)
        midpoint = torch.tensor([[[.25, -.5]], [[.25, -.5]], [[0., 1.]], [[0., 1.]]])
        torch.testing.assert_close(pair_losses(midpoint, targets), floor)
        self.assertTrue((floor > 0).all())
        for shared in (targets[::2], targets[1::2], torch.zeros_like(targets[::2])):
            self.assertTrue((pair_losses(shared.repeat_interleave(2, dim=0), targets) >= floor).all())

    def test_seed_replay_keeps_controls_fixed_and_counts_pairs_once(self):
        torch.set_num_threads(1)
        calibration = paired_panel(pairs=16, seed=300)
        scoring = paired_panel(pairs=7, seed=100)
        report = evaluate_seed(29, calibration, scoring, steps=2)
        self.assertEqual(report, evaluate_seed(29, calibration, scoring, steps=2))
        self.assertEqual(7, report['differing_teacher_pairs'])
        initial, trained = report['stages']
        self.assertEqual((0, 2), (initial['step'], trained['step']))
        for name in ('swap', 'brightness', 'shared_floor'):
            for stage in (initial, trained):
                self.assertEqual(7, sum(stage[name][field] for field in ('wins', 'losses', 'ties')))
        for name in ('brightness', 'shared_floor'):
            self.assertEqual(initial[name]['baseline_mean'], trained[name]['baseline_mean'])
