from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from experiments.multiblock_teacher_sources import reopen_teacher_sources
from jepa_lab.cifar10 import make_manifest
from jepa_lab.compare import write_report
from jepa_lab.selection import make_pilot
from jepa_lab.variants.cifar_batches import CifarTrainingData
from jepa_lab.variants.multiblock_pair import train_pair
from jepa_lab.variants.multiblock_train import _digest, _sources
from experiments.run_multiblock_position_20261125 import declared_specs
from test_cifar10_train import Fixture


class TeacherSourceTests(unittest.TestCase):
    def test_checks_hashes_and_reopens_frozen_pairs_before_any_image_read(self):
        torch.set_num_threads(1)
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        manifest = make_manifest(Fixture(root), Fixture(root, train=False))
        write_report(root/'manifest.json', manifest)
        with patch('jepa_lab.variants.cifar_batches.CIFAR10Binary', Fixture):
            data = CifarTrainingData(root, root/'manifest.json')
        selection = make_pilot(manifest, data.labels, train_per_class=5, validation_per_class=1)
        import platform
        protocol = dict(version=1, contrast='position', seeds=[29, 31, 37], fitting_rows=50,
                        folds=5, fold_seed=29, ridge_alpha=.1, config=dict(patch_dim=48, embedding_dim=8),
                        steps=1, batch_size=2, code_sha256=_digest(_sources()),
                        runtime=dict(torch=str(torch.__version__), python=platform.python_version(), cpu_threads=1),
                        position_objective=dict(kind='cyclic_target_block_margin_v1', margin=.1, weight=.25))
        specs = tuple(declared_specs(protocol, data, selection))
        published = dict(manifest_sha256=manifest['manifest_sha256'], selection_sha256=selection['selection_sha256'],
                         code_sha256=protocol['code_sha256'], seed_results=[
                             dict(seed=seed, training=train_pair(data, root/f'seed-{seed}', spec))
                             for seed, spec in specs])
        Fixture.accessed.clear()

        models = reopen_teacher_sources(data, selection, root, protocol, published)
        self.assertEqual(9, len(models))
        self.assertTrue(all(not model.training for model in models.values()))
        self.assertEqual([], Fixture.accessed)

        checkpoint = root/'seed-37'/'position_margin.pt'
        with checkpoint.open('ab') as handle:
            handle.write(b'invalid')
        with patch('experiments.multiblock_teacher_sources.verify_pair', side_effect=AssertionError('loaded')), \
                self.assertRaisesRegex(ValueError, 'published digest'):
            reopen_teacher_sources(data, selection, root, protocol, published)
        self.assertEqual([], Fixture.accessed)
