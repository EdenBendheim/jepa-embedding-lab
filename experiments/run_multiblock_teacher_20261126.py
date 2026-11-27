"""Run the predeclared frozen content and position controls on fitting rows."""

import argparse
import json
from pathlib import Path
from statistics import mean

import torch

from experiments.multiblock_audit_masks import balanced_masks
from experiments.multiblock_teacher_audit import measure_teacher_panel
from experiments.multiblock_teacher_sources import reopen_teacher_sources
from experiments.run_multiblock_position_20261125 import PROTOCOL as PILOT_PROTOCOL
from jepa_lab.compare import write_report
from jepa_lab.objective_run import file_sha
from jepa_lab.selection import validate_pilot
from jepa_lab.variants.cifar_batches import CifarTrainingData
from jepa_lab.variants.multiblock_train import _digest, _mask_digest, _sources


HERE = Path(__file__).parent
PROTOCOL = HERE / 'multiblock-teacher-protocol-20261126.json'
PILOT_RESULTS = HERE / 'multiblock-position-results-20261125.json'


def summarize(cells):
    per_seed = {
        model: {view: {key: mean(row['contrasts'][key] for row in rows)
                       for key in rows[0]['contrasts']}
                for view, rows in views.items()}
        for model, views in cells.items()
    }
    by_arm = {}
    for name, views in per_seed.items():
        by_arm.setdefault(name.split('/')[1], []).append(views)
    return per_seed, {
        arm: {view: {key: mean(seed[view][key] for seed in seeds)
                     for key in seeds[0][view]}
              for view in seeds[0]}
        for arm, seeds in by_arm.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('data/cifar-10-batches-bin'))
    parser.add_argument('--manifest', type=Path, default=Path('runs/cifar10-manifest.json'))
    parser.add_argument('--selection', type=Path, default=Path('runs/pilot-selection-20261009.json'))
    parser.add_argument('--exposure', type=Path,
                        default=Path('runs/multiblock-budget-20261118/observed-exposure.json'))
    parser.add_argument('--checkpoints', type=Path, default=Path('runs/multiblock-position-20261125'))
    parser.add_argument('--output', type=Path, default=Path('runs/multiblock-teacher-20261126/audit.json'))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--preflight', action='store_true')
    mode.add_argument('--replay', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    try:
        protocol = json.loads(PROTOCOL.read_text())
        pilot = json.loads(PILOT_PROTOCOL.read_text())
        published = json.loads(PILOT_RESULTS.read_text())
        if protocol['version'] != 1 or _digest(_sources()) != pilot['code_sha256']:
            raise ValueError('Use the package revision pinned by the prior pilot')
        declared_sources = protocol['experiment_files']
        if any(file_sha(HERE / name) != digest for name, digest in declared_sources.items()):
            raise ValueError('Experiment sources differ from the declared protocol')
        pins = ((args.manifest, pilot['manifest_file_sha256']), (args.selection, pilot['selection_file_sha256']),
                (args.exposure, pilot['exposure_file_sha256']))
        if any(file_sha(path) != digest for path, digest in pins):
            raise ValueError('The original manifest, fitting selection and exposure record are required')
        if any(args.output.resolve().is_relative_to(path.resolve()) for path in (args.root, args.checkpoints)):
            raise ValueError('Store reports outside the image and checkpoint directories')
        if args.replay and not args.output.is_file():
            raise ValueError('Replay requires a saved audit')
        masks = balanced_masks(protocol['mask_seed'])
        if _mask_digest(masks) != protocol['mask_sha256']:
            raise ValueError('Audit mask schedule differs from the declaration')

        data = CifarTrainingData(args.root, args.manifest)
        selection = validate_pilot(json.loads(args.selection.read_text()), data.manifest, data.labels)
        indices = selection['partitions']['train']['indices']
        models = reopen_teacher_sources(data, selection, args.checkpoints, pilot, published)
        if (len(indices), len(models)) != (protocol['rows'], protocol['models']):
            raise ValueError('Fitting panel or checkpoint count differs from the declaration')
        if args.preflight:
            print(json.dumps(dict(preflight=True, protocol_sha256=file_sha(PROTOCOL))))
            return
        cells = measure_teacher_panel(data, indices, models, masks, batch_size=protocol['batch_size'])
        if any(file_sha(path) != digest for path, digest in pins):
            raise ValueError('A pinned dataset input changed during the audit')
        per_seed, averages = summarize(cells)
        result = dict(version=1, fitting_rows=len(indices), partition='train',
                      protocol_sha256=file_sha(PROTOCOL), prior_pilot_sha256=file_sha(PILOT_RESULTS),
                      mask_sha256=protocol['mask_sha256'], validation_images_indexed=False,
                      test_images_indexed=False, seed_means=per_seed, arm_means=averages, cells=cells)
        if args.output.exists():
            if json.loads(args.output.read_text()) != result:
                raise ValueError('Rescored audit differs from the saved result')
        else:
            write_report(args.output, result)
        print(json.dumps(dict(output=str(args.output), arm_means=averages)))
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
