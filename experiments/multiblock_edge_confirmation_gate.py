"""Authorize only the exact recorded validation reservation for indexing."""

import json

import torch

from jepa_lab.exposure import load_exposure_bundle, make_ledger_confirmation
from jepa_lab.objective_run import file_sha


def open_registered_rows(data, directory, reference, exposure, settings):
    """Check the frozen lock and extended ledger, then expose an ordered reader."""
    previous = load_exposure_bundle(exposure, data.manifest, data.labels)
    ledger = previous['ledger']
    if ledger['ledger_sha256'] != settings['ledger_sha256']:
        raise ValueError('Original validation exposure ledger differs from the protocol')
    selected = make_ledger_confirmation(
        data.manifest, data.labels, reference, ledger,
        validation_per_class=settings['validation_per_class'], seed=settings['reservation_seed'])
    reservation = directory / 'confirmation-selection.json'
    observed = load_exposure_bundle(directory / 'observed-exposure.json', data.manifest, data.labels)
    receipt = json.loads((directory / 'observation-receipt.json').read_text())
    source = dict(path=str(reservation.resolve()), file_sha256=file_sha(reservation),
                  selection_sha256=selected['selection_sha256'])
    expected_receipt = dict(selection_sha256=selected['selection_sha256'],
                            heads_lock_sha256=file_sha(directory / 'heads-lock.json'),
                            exposure_bundle_sha256=observed['bundle_sha256'])
    sources = sorted([*previous['source_files'], source], key=lambda record: record['path'])
    indices = tuple(selected['partitions']['validation']['indices'])
    previously_observed = set(ledger['observed_validation_indices'])
    if (json.loads(reservation.read_text()) != selected or receipt != expected_receipt
            or observed['source_files'] != sources
            or set(observed['ledger']['observed_validation_indices']) != previously_observed | set(indices)
            or previously_observed.intersection(indices)):
        raise ValueError('Fresh image access requires the exact locked-head and exposure receipt')

    offset = 0

    def read(batch):
        nonlocal offset
        if not batch or tuple(batch) != indices[offset:offset + len(batch)]:
            raise ValueError('Index only the next rows in the recorded validation order')
        rows = [data._dataset[index] for index in batch]
        offset += len(rows)
        return torch.stack([image for image, _ in rows]), torch.tensor([label for _, label in rows])
    return indices, read
