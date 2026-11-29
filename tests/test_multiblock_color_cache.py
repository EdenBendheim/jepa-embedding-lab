from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from experiments.multiblock_color_cache import read_color_cache, save_color_cache


class ColorCacheTests(unittest.TestCase):
    def test_round_trip_with_identity_and_tensor_tamper_checks(self):
        path = Path(self.enterContext(TemporaryDirectory())) / 'cache.pt'
        identity = {'protocol': 'declared'}
        errors = {'arm/original': torch.zeros(4, 6, 4, dtype=torch.float64)}
        distances = {'near': torch.zeros(6, 2, dtype=torch.float64)}
        options = dict(error_shapes={'arm/original': (4, 6, 4)}, distance_shapes={'near': (6, 2)})
        save_color_cache(path, identity, errors, distances)
        with self.assertRaises(FileExistsError):
            save_color_cache(path, identity, errors, distances)
        actual, observed = read_color_cache(path, identity, **options)
        self.assertTrue(torch.equal(actual['arm/original'], errors['arm/original']))
        self.assertTrue(torch.equal(observed['near'], distances['near']))
        with self.assertRaisesRegex(ValueError, 'identity'):
            read_color_cache(path, {'protocol': 'changed'}, **options)
        state = torch.load(path, weights_only=True)
        state['errors']['arm/original'][0, 0, 0] = 1.
        torch.save(state, path)
        with self.assertRaisesRegex(ValueError, 'digests'):
            read_color_cache(path, identity, **options)
