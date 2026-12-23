import unittest

import torch

from experiments.run_synthetic_context_controls_20261222 import CONFIG, compare_seed, make_panel, teacher_all
from jepa_lab.model import JEPA, gather


class SyntheticContextControlsTests(unittest.TestCase):
    def test_frozen_teacher_targets_match_the_model_forward_and_counts_are_paired(self):
        torch.set_num_threads(1)
        panel = make_panel()
        with torch.random.fork_rng(devices=[]):
            model = JEPA(CONFIG).eval()
            with torch.inference_mode():
                target = model(panel.images, panel.context, panel.targets)[1]
            torch.testing.assert_close(gather(teacher_all(model, panel.images), panel.targets), target)
        state = torch.get_rng_state()
        report = compare_seed(29, panel, steps=2)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(report, compare_seed(29, panel, steps=2))
        for name, row in report.items():
            if name != 'seed':
                self.assertEqual(32, row['rows'])
                self.assertEqual(row['rows'], row['wins'] + row['losses'] + row['ties'])
