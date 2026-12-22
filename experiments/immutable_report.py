"""Publish a local experiment report once, with exact verification on retry."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory


def publish_report(path, report, *, verify=False):
    path = Path(path)
    payload = (json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + '\n').encode('utf-8')

    def verify_existing():
        with path.open('rb') as stream:
            saved = stream.read(len(payload) + 1)
        if saved != payload:
            raise ValueError('Saved report differs from the reproduced result')

    if path.exists() or verify:
        verify_existing()
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / 'report.json'
        staged.write_bytes(payload)
        try:
            os.link(staged, path)
        except FileExistsError:
            verify_existing()
