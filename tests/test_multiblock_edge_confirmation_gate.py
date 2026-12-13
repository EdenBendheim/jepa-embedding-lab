import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from experiments.multiblock_edge_confirmation_gate import open_registered_rows
from experiments.multiblock_frozen import register_validation
from jepa_lab.cifar10 import make_manifest
from jepa_lab.compare import write_report
from jepa_lab.exposure import make_exposure_bundle
from jepa_lab.objective_run import file_sha
from jepa_lab.selection import make_pilot
from test_cifar10_train import Fixture
from types import SimpleNamespace


class EdgeConfirmationGateTests(unittest.TestCase):
    def test_rejects_tampered_receipts_without_indexing_and_reads_exact_order(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            train = Fixture(root)
            manifest = make_manifest(train, Fixture(root, train=False))
            data = SimpleNamespace(manifest=manifest, labels=train.labels, _dataset=train)
            reference = make_pilot(manifest, train.labels, train_per_class=2, validation_per_class=1)
            reference_path = root / 'pilot.json'
            write_report(reference_path, reference)
            previous = root / 'previous.json'
            bundle = make_exposure_bundle(manifest, train.labels, [(reference_path, file_sha(reference_path))])
            write_report(previous, bundle)
            directory = root / 'run'
            directory.mkdir()
            (directory / 'heads-lock.json').write_text('synthetic fitted heads lock')
            Fixture.accessed.clear()
            selected, _ = register_validation(data, directory, reference, previous, per_class=1, seed=13)
            settings = dict(validation_per_class=1, reservation_seed=13, ledger_sha256=bundle['ledger']['ledger_sha256'])
            picked, read = open_registered_rows(data, directory, reference, previous, settings)
            self.assertEqual(picked, tuple(selected['partitions']['validation']['indices']))
            with self.assertRaisesRegex(ValueError, 'next rows'):
                read(picked[1:3])
            self.assertEqual([], Fixture.accessed)
            read(picked[:3])
            self.assertEqual([(True, index) for index in picked[:3]], Fixture.accessed)
            receipt = directory / 'observation-receipt.json'
            document = json.loads(receipt.read_text())
            write_report(receipt, document | {'heads_lock_sha256': 'not the locked heads'})
            with self.assertRaisesRegex(ValueError, 'exact locked-head'):
                open_registered_rows(data, directory, reference, previous, settings)
            self.assertEqual(3, len(Fixture.accessed))
