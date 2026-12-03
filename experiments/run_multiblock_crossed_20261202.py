"""Run or replay the December 2 crossed predictor and teacher color audit."""

import argparse
import json
from pathlib import Path

import torch

from experiments.multiblock_audit_masks import balanced_masks
from experiments.multiblock_color_cache import read_color_cache, save_color_cache
from experiments.multiblock_crossed_color import CELLS, VIEWS, measure_crossed_panel, summarize_crossed_errors
from experiments.multiblock_teacher_sources import reopen_teacher_sources
from experiments.run_multiblock_caliper_20261201 import (
    ARMS, PILOT_RESULTS, PROTOCOL as PAIRED_PROTOCOL, load_declaration as load_paired, verify_inputs,
)
from jepa_lab.analysis.spatial_cache import tensor_sha
from jepa_lab.compare import write_report
from jepa_lab.objective_run import file_sha
from jepa_lab.selection import validate_pilot
from jepa_lab.variants.cifar_batches import CifarTrainingData
from jepa_lab.variants.multiblock_train import _mask_digest


HERE = Path(__file__).parent
PROTOCOL = HERE / 'multiblock-crossed-protocol-20261202.json'
PAIRED_REPORT = HERE / 'multiblock-caliper-results-20261201.json'


def load_declaration():
    protocol = json.loads(PROTOCOL.read_text())
    if protocol['version'] != 1 or protocol['cells'] != list(CELLS):
        raise ValueError('Crossed audit declaration differs')
    pins = {PAIRED_PROTOCOL.name: protocol['paired_protocol_sha256'],
            PAIRED_REPORT.name: protocol['paired_report_sha256']}
    if any(file_sha(HERE / name) != sha for name, sha in (pins | protocol['experiment_files']).items()):
        raise ValueError('Pinned audit source or reference differs')
    paired, regional, pilot = load_paired()
    return protocol, paired, regional, pilot


def verify_reference(protocol, errors, matching):
    if {key: tensor_sha(tensor) for key, tensor in matching.items()} != protocol['matching_sha256']:
        raise ValueError('Anchor support or donor offsets differ from the December 1 audit')
    diagonal = {}
    for key, tensor in errors.items():
        model, predictor, teacher = key.rsplit('/', 2)
        if predictor == teacher:
            diagonal[f'{model}/{predictor}'] = tensor_sha(tensor)
    if diagonal != protocol['diagonal_sha256']:
        raise ValueError('Diagonal losses differ from the December 1 audit')


def run(args):
    protocol, paired, regional, pilot = load_declaration()
    inputs = ((args.manifest, pilot['manifest_file_sha256']), (args.selection, pilot['selection_file_sha256']),
              (args.exposure, pilot['exposure_file_sha256']))
    verify_inputs(inputs)
    if any(args.directory.resolve().is_relative_to(path.resolve()) for path in (args.root, args.checkpoints)):
        raise ValueError('Keep outputs outside dataset and checkpoint directories')
    masks = balanced_masks(regional['mask_seed'])
    if _mask_digest(masks) != regional['mask_sha256']:
        raise ValueError('Mask schedule differs')
    rows, donors = regional['rows'], regional['donor_count']
    identity = dict(protocol_sha256=file_sha(PROTOCOL), pilot_sha256=file_sha(PILOT_RESULTS), rows=rows)
    cache = args.directory / 'crossed-losses.pt'
    if args.preflight or not cache.exists():
        if args.replay:
            raise ValueError('Replay requires the original crossed-loss cache')
        data = CifarTrainingData(args.root, args.manifest)
        selection = validate_pilot(json.loads(args.selection.read_text()), data.manifest, data.labels)
        indices = selection['partitions']['train']['indices']
        if len(indices) != rows:
            raise ValueError('Fitting panel differs from the declared size')
        models = reopen_teacher_sources(data, selection, args.checkpoints, pilot,
                                        json.loads(PILOT_RESULTS.read_text()))
        if args.preflight:
            expected = {f'{name}/{view}' for name in models for view in VIEWS}
            if protocol['diagonal_sha256'].keys() != expected:
                raise ValueError('Declare both diagonal tensors for every model')
            return dict(preflight=True, **identity)
        errors, matching = measure_crossed_panel(data, indices, models, masks,
            batch_size=regional['batch_size'], donor_count=donors,
            cap=paired['global_cap'], width=paired['global_bin_width'])
        verify_inputs(inputs)
        verify_reference(protocol, errors, matching)
        save_color_cache(cache, identity, errors, matching)
    shapes = {f'{seed}/{arm}/{cell}': (len(masks), rows, 1 + 2 * donors)
              for seed in pilot['seeds'] for arm in ARMS for cell in CELLS}
    errors, matching = read_color_cache(cache, identity, error_shapes=shapes,
                                       distance_shapes=dict(support=(rows,), offsets=(rows, donors, 2)))
    verify_reference(protocol, errors, matching)
    support = matching['support'] == 1
    report = dict(identity=identity, partition='train', supported_rows=int(support.sum()),
                  pairs=int(support.sum()) * donors, diagonals_reproduced=True,
                  **summarize_crossed_errors(errors, support))
    output = args.directory / 'audit.json'
    if output.exists():
        if json.loads(output.read_text()) != report:
            raise ValueError('Replayed audit differs from the saved report')
    else:
        write_report(output, report)
    return dict(report=str(output), supported_rows=report['supported_rows'],
                arm_far_minus_near=report['arm_far_minus_near'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('data/cifar-10-batches-bin'))
    parser.add_argument('--manifest', type=Path, default=Path('runs/cifar10-manifest.json'))
    parser.add_argument('--selection', type=Path, default=Path('runs/pilot-selection-20261009.json'))
    parser.add_argument('--exposure', type=Path,
                        default=Path('runs/multiblock-budget-20261118/observed-exposure.json'))
    parser.add_argument('--checkpoints', type=Path, default=Path('runs/multiblock-position-20261125'))
    parser.add_argument('--directory', type=Path, default=Path('runs/multiblock-crossed-20261202'))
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
