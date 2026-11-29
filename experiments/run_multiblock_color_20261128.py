"""Run the declared color-matched donor audit on frozen fitting examples."""

import argparse
import json
from pathlib import Path
from statistics import mean

import torch

from jepa_lab.compare import write_report
from jepa_lab.objective_run import file_sha
from jepa_lab.selection import validate_pilot
from jepa_lab.variants.cifar_batches import CifarTrainingData
from jepa_lab.variants.multiblock_train import _digest, _mask_digest, _sources

from experiments.multiblock_audit_masks import balanced_masks
from experiments.multiblock_color_cache import read_color_cache, save_color_cache
from experiments.multiblock_color_errors import DONOR_GROUPS, ERROR_COLUMNS, summarize_errors
from experiments.multiblock_color_panel import VIEWS, measure_color_panel
from experiments.multiblock_teacher_sources import reopen_teacher_sources
from experiments.run_multiblock_teacher_20261126 import PILOT_PROTOCOL, PILOT_RESULTS


HERE = Path(__file__).parent
PROTOCOL = HERE / 'multiblock-color-protocol-20261128.json'
ARMS = ('prediction_only', 'position_margin', 'random')


def summarize(identity, errors, distances):
    seeds = {name: summarize_errors(matrix.mean(dim=0)) for name, matrix in errors.items()}
    averages = {}
    for arm in ARMS:
        averages[arm] = {}
        for view in VIEWS:
            scores = [value for name, value in seeds.items() if name.endswith(f'/{arm}/{view}')]
            averages[arm][view] = {
                metric: {key: mean(score[metric][key] for score in scores) for key in columns}
                for metric, columns in scores[0].items()
            }
    colors = {name: dict(mean=float(entries.mean()), p90=float(entries.flatten().quantile(.9)))
              for name, entries in distances.items()}
    return dict(identity=identity, partition='train', color_distances=colors, seed_scores=seeds, arm_scores=averages)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('data/cifar-10-batches-bin'))
    parser.add_argument('--manifest', type=Path, default=Path('runs/cifar10-manifest.json'))
    parser.add_argument('--selection', type=Path, default=Path('runs/pilot-selection-20261009.json'))
    parser.add_argument('--exposure', type=Path,
                        default=Path('runs/multiblock-budget-20261118/observed-exposure.json'))
    parser.add_argument('--checkpoints', type=Path, default=Path('runs/multiblock-position-20261125'))
    parser.add_argument('--directory', type=Path, default=Path('runs/multiblock-color-20261128'))
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--preflight', action='store_true')
    action.add_argument('--replay', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    try:
        protocol = json.loads(PROTOCOL.read_text())
        pilot = json.loads(PILOT_PROTOCOL.read_text())
        if protocol['version'] != 1 or _digest(_sources()) != pilot['code_sha256']:
            raise ValueError('Package differs from the declared pilot')
        if any(file_sha(HERE / name) != digest for name, digest in protocol['experiment_files'].items()):
            raise ValueError('Experiment source differs from the declared protocol')
        pins = ((args.manifest, pilot['manifest_file_sha256']), (args.selection, pilot['selection_file_sha256']),
                (args.exposure, pilot['exposure_file_sha256']))
        if any(file_sha(path) != digest for path, digest in pins):
            raise ValueError('Manifest, fitting selection or exposure record differs from the declaration')
        if any(args.directory.resolve().is_relative_to(path.resolve()) for path in (args.root, args.checkpoints)):
            raise ValueError('Keep the report and cache outside the image and checkpoint directories')
        masks = balanced_masks(protocol['mask_seed'])
        if _mask_digest(masks) != protocol['mask_sha256']:
            raise ValueError('Mask schedule differs from the declaration')

        rows, count = protocol['rows'], protocol['donor_count']
        identity = dict(protocol_sha256=file_sha(PROTOCOL), pilot_sha256=file_sha(PILOT_RESULTS), rows=rows)
        error_shapes = {f'{seed}/{arm}/{view}': (len(masks), rows, len(ERROR_COLUMNS))
                        for seed in pilot['seeds'] for arm in ARMS for view in VIEWS}
        distance_shapes = {name: (rows, count) for name in DONOR_GROUPS}
        cache = args.directory / 'scalar-errors.pt'
        report_path = args.directory / 'audit.json'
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
                print(json.dumps(dict(preflight=True, **identity)))
                return
            errors, distances = measure_color_panel(data, indices, models, masks,
                batch_size=protocol['batch_size'], donor_count=count, donor_seed=protocol['donor_seed'])
            if any(file_sha(path) != digest for path, digest in pins):
                raise ValueError('A pinned input changed during inference')
            save_color_cache(cache, identity, errors, distances)
        errors, distances = read_color_cache(cache, identity, error_shapes=error_shapes,
                                             distance_shapes=distance_shapes)
        report = summarize(identity, errors, distances)
        if report_path.exists():
            if json.loads(report_path.read_text()) != report:
                raise ValueError('Replayed audit differs from the saved report')
        else:
            write_report(report_path, report)
        print(json.dumps(dict(report=str(report_path), color_distances=report['color_distances'])))
    except (KeyError, OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
