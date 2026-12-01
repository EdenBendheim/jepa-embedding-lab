"""Audit regional donor matching and within-quadrant layout on fixed fitting rows."""

import argparse
import json
from pathlib import Path

import torch

from jepa_lab.compare import write_report
from jepa_lab.objective_run import file_sha
from jepa_lab.selection import validate_pilot
from jepa_lab.variants.cifar_batches import CifarTrainingData
from jepa_lab.variants.multiblock_train import _digest, _mask_digest, _sources

from experiments.multiblock_audit_masks import balanced_masks
from experiments.multiblock_color_cache import read_color_cache, save_color_cache
from experiments.multiblock_donor_balance import balance_shapes, donor_balance, summarize_balance
from experiments.multiblock_regional_colors import MATCHES
from experiments.multiblock_regional_panel import VIEWS, measure_regional_panel
from experiments.multiblock_regional_reference import verify_global_reference
from experiments.multiblock_regional_summary import summarize_regional_errors
from experiments.multiblock_teacher_sources import reopen_teacher_sources
from experiments.run_multiblock_color_20261128 import ARMS, PILOT_PROTOCOL, PILOT_RESULTS


HERE = Path(__file__).parent
PROTOCOL = HERE / 'multiblock-regional-protocol-20261130.json'
REFERENCE = HERE / 'multiblock-color-results-20261128.json'


def load_declaration():
    protocol = json.loads(PROTOCOL.read_text())
    prior_protocol = HERE / 'multiblock-color-protocol-20261128.json'
    if protocol['version'] != 1 or file_sha(prior_protocol) != protocol['prior_protocol_sha256']:
        raise ValueError('Regional declaration or prior protocol differs')
    prior = json.loads(prior_protocol.read_text())
    pins = prior['experiment_files'] | protocol['experiment_files']
    if any(file_sha(HERE / name) != digest for name, digest in pins.items()):
        raise ValueError('Experiment source or aggregate differs from the declaration')
    pilot = json.loads(PILOT_PROTOCOL.read_text())
    if _digest(_sources()) != pilot['code_sha256']:
        raise ValueError('Package differs from the declared pilot')
    if any(protocol[key] != prior[key] for key in ('rows', 'batch_size', 'donor_count', 'mask_sha256')):
        raise ValueError('The regional audit must retain the prior panel and scoring dimensions')
    return protocol, pilot


def run(args):
    protocol, pilot = load_declaration()
    inputs = ((args.manifest, pilot['manifest_file_sha256']), (args.selection, pilot['selection_file_sha256']),
              (args.exposure, pilot['exposure_file_sha256']))
    if any(file_sha(path) != digest for path, digest in inputs):
        raise ValueError('Manifest, selection or exposure record differs')
    if any(args.directory.resolve().is_relative_to(path.resolve()) for path in (args.root, args.checkpoints)):
        raise ValueError('Keep outputs outside dataset and checkpoint directories')
    masks = balanced_masks(protocol['mask_seed'])
    if _mask_digest(masks) != protocol['mask_sha256']:
        raise ValueError('Mask schedule differs')

    rows, donors = protocol['rows'], protocol['donor_count']
    identity = dict(protocol_sha256=file_sha(PROTOCOL), pilot_sha256=file_sha(PILOT_RESULTS),
                    reference_sha256=file_sha(REFERENCE), rows=rows)
    cache = args.directory / 'scalar-errors.pt'
    if args.preflight or not cache.exists():
        if args.replay:
            raise ValueError('Replay requires the original scalar-error cache')
        data = CifarTrainingData(args.root, args.manifest)
        selection = validate_pilot(json.loads(args.selection.read_text()), data.manifest, data.labels)
        indices = selection['partitions']['train']['indices']
        models = reopen_teacher_sources(data, selection, args.checkpoints, pilot,
                                        json.loads(PILOT_RESULTS.read_text()))
        if len(indices) != rows:
            raise ValueError('Fitting panel differs from the declared size')
        if args.preflight:
            return dict(preflight=True, **identity)
        errors, descriptors, matches = measure_regional_panel(data, indices, models, masks,
            batch_size=protocol['batch_size'], donor_count=donors, shuffle_seed=protocol['shuffle_seed'])
        if any(file_sha(path) != digest for path, digest in inputs):
            raise ValueError('A pinned input changed during inference')
        save_color_cache(cache, identity, errors, donor_balance(descriptors, matches))

    shapes = {f'{seed}/{arm}/{view}': (len(masks), rows, 1 + len(MATCHES))
              for seed in pilot['seeds'] for arm in ARMS for view in VIEWS}
    errors, balance = read_color_cache(cache, identity, error_shapes=shapes,
                                       distance_shapes=balance_shapes(rows, donors))
    summary = summarize_regional_errors(errors)
    balance_summary = summarize_balance(balance)
    verify_global_reference(summary, balance_summary, json.loads(REFERENCE.read_text()))
    report = dict(identity=identity, partition='train', balance=balance_summary,
                  global_reference_reproduced=True, **summary)
    output = args.directory / 'audit.json'
    if output.exists():
        if json.loads(output.read_text()) != report:
            raise ValueError('Replayed audit differs from the saved report')
    else:
        write_report(output, report)
    return dict(report=str(output), arm_gap_means=report['arm_gap_means'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('data/cifar-10-batches-bin'))
    parser.add_argument('--manifest', type=Path, default=Path('runs/cifar10-manifest.json'))
    parser.add_argument('--selection', type=Path, default=Path('runs/pilot-selection-20261009.json'))
    parser.add_argument('--exposure', type=Path,
                        default=Path('runs/multiblock-budget-20261118/observed-exposure.json'))
    parser.add_argument('--checkpoints', type=Path, default=Path('runs/multiblock-position-20261125'))
    parser.add_argument('--directory', type=Path, default=Path('runs/multiblock-regional-20261130'))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--preflight', action='store_true')
    mode.add_argument('--replay', action='store_true')
    torch.set_num_threads(1)
    try:
        print(json.dumps(run(parser.parse_args())))
    except (KeyError, OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
