"""Score the registered validation panel with its already locked ridge heads."""

import argparse
import json

import torch

from experiments.multiblock_audit_panel import _fingerprints, _read_cache
from experiments.multiblock_color_readout import RGB_SOURCE
from experiments.multiblock_edge_comparison import encoder_sources
from experiments.multiblock_edge_confirmation_features import confirmation_inputs, extract_confirmation_features
from experiments.multiblock_edge_confirmation_gate import open_registered_rows
from experiments.multiblock_edge_confirmation_heads import fit_context, load_locked_heads
from experiments.multiblock_edge_confirmation_scoring import score_confirmation_heads
from experiments.multiblock_edge_panel import EDGE_SOURCE
from experiments.multiblock_teacher_sources import reopen_teacher_sources
from experiments.prepare_multiblock_edge_confirmation_20261212 import (
    add_paths, load_data, load_fitting, validate_destination,
)
from experiments.run_multiblock_readout_20261206 import write_panel
from jepa_lab.compare import write_report
from jepa_lab.objective_run import file_sha
from jepa_lab.ridge import RidgeConfig
from jepa_lab.variants.multiblock_train import _digest


def observation_identity(directory, fitting_identity):
    reservation = directory / 'confirmation-selection.json'
    exposure = directory / 'observed-exposure.json'
    receipt_path = directory / 'observation-receipt.json'
    receipt = json.loads(receipt_path.read_text())
    if (receipt['heads_lock_sha256'] != file_sha(directory / 'heads-lock.json')
            or receipt['selection_sha256'] != json.loads(reservation.read_text())['selection_sha256']
            or receipt['exposure_bundle_sha256'] != json.loads(exposure.read_text())['bundle_sha256']):
        raise ValueError('Observation receipt differs from the original head lock or reservation')
    return dict(fitting=fitting_identity, observation=receipt, reservation_file_sha256=file_sha(reservation),
                exposure_file_sha256=file_sha(exposure), observation_receipt_sha256=file_sha(receipt_path))


def raw_widths(fitting, sources):
    return {name: fitting[name].shape[1] for name in (RGB_SOURCE, EDGE_SOURCE, *sources)}


def build_report(raw, labels, heads, seeds, identity):
    features = confirmation_inputs(raw, encoder_sources(seeds))
    return dict(identity=identity, partition='project validation from official train',
                features_sha256=_digest(_fingerprints(raw)), labels_sha256=_digest(labels.tolist()),
                **score_confirmation_heads(features, labels, heads, seeds))


def run(args):
    validate_destination(args)
    settings, fitting, fit_labels, fitting_identity, pilot, published = load_fitting(args)
    context = fit_context(fitting, fit_labels, fitting_identity, RidgeConfig(settings['alpha']))
    heads = load_locked_heads(args.directory, context)
    data, reference = load_data(args, pilot, fitting_identity)
    indices, read = open_registered_rows(data, args.directory, reference, args.exposure, settings)
    identity = observation_identity(args.directory, fitting_identity)
    labels = torch.tensor([data.labels[index] for index in indices], dtype=torch.long)
    cache = args.directory / 'validation-features.pt'
    expected = raw_widths(fitting, encoder_sources(pilot['seeds']))
    if not cache.exists():
        models = reopen_teacher_sources(data, reference, args.checkpoints, pilot, published)
        raw = extract_confirmation_features(read, indices, models, data.labels, batch_size=settings['batch_size'])
        write_panel(cache, identity, labels, raw)
    raw = _read_cache(cache, identity, expected, labels)
    report = build_report(raw, labels, heads, pilot['seeds'], identity)
    output = args.directory / 'validation.json'
    if output.exists():
        if json.loads(output.read_text()) != report:
            raise ValueError('Validation report differs from the locked replay')
    else:
        write_report(output, report)
    return dict(report=str(output), rows=report['rows'], heads=len(heads),
                primary=report['primary_rgb_edges_vs_rgb']['accuracy_delta'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_paths(parser)
    torch.set_num_threads(1)
    try:
        print(json.dumps(run(parser.parse_args())))
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
