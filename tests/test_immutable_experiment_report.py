from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import patch

from experiments import immutable_report


class ImmutableReportTests(unittest.TestCase):
    def test_verification_is_read_only_and_a_retry_requires_identical_bytes(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'result.json'
            with self.assertRaises(FileNotFoundError):
                immutable_report.publish_report(path, {'run': 1}, verify=True)
            self.assertFalse(path.exists())
            immutable_report.publish_report(path, {'run': 1})
            immutable_report.publish_report(path, {'run': 1}, verify=True)
            with self.assertRaisesRegex(ValueError, 'differs'):
                immutable_report.publish_report(path, {'run': 2})
            self.assertEqual({'run': 1}, json.loads(path.read_text()))

    def test_two_concurrent_writers_cannot_replace_the_winner(self):
        real_link = immutable_report.os.link
        for values, expected_errors in (((1, 2), 1), ((1, 1), 0)):
            with self.subTest(values=values), TemporaryDirectory() as directory:
                path = Path(directory) / 'result.json'
                barrier = Barrier(2)

                def concurrent_link(source, target):
                    barrier.wait(5)
                    real_link(source, target)

                with patch.object(immutable_report.os, 'link', side_effect=concurrent_link):
                    with ThreadPoolExecutor(max_workers=2) as workers:
                        futures = [workers.submit(immutable_report.publish_report, path, {'run': n}) for n in values]
                        failures = [future.exception(timeout=6) for future in futures if future.exception(timeout=6)]
                self.assertEqual(expected_errors, len(failures))
                self.assertTrue(all(isinstance(error, ValueError) for error in failures))
                self.assertIn(json.loads(path.read_text())['run'], values)
                self.assertEqual([path], list(path.parent.iterdir()))
