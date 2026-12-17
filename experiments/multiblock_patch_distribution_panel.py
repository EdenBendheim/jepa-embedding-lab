"""Prepare and verify invariant patch statistics on the fixed fitting rows."""

import json
from pathlib import Path
from types import SimpleNamespace

import torch

from experiments.multiblock_audit_panel import _fingerprints, _read_cache
from experiments.multiblock_patch_statistics import WIDTHS, quadrant_patch_statistics
from experiments.multiblock_patch_transfer_panel import DIRECTORY as TRANSFER_DIRECTORY
from experiments.multiblock_patch_transfer_panel import PATCH_REPORT_SHA, parser
from experiments.multiblock_quadrant_shuffle import shuffle_within_quadrants
from experiments.run_multiblock_caliper_20261201 import verify_inputs
from experiments.run_multiblock_patch_edges_20261213 import load_inputs
from experiments.run_multiblock_readout_20261206 import load_declaration, write_panel
from jepa_lab.objective_run import file_sha
from jepa_lab.selection import validate_pilot
from jepa_lab.variants.cifar_batches import CifarTrainingData
from jepa_lab.variants.multiblock_train import _digest


DIRECTORY = Path('runs/multiblock-patch-distributions-20261216')
PROTOCOL = Path(__file__).with_name('MULTIBLOCK-PATCH-DISTRIBUTIONS-2026-12-16-PROTOCOL.md')
TRANSFER_REPORT_SHA = '71487ba72ff317f5a4b84e564712c7827cc0de25c46863b02e6212d60287443c'


def _extract(args, protocol, labels, patch_identity, pilot):
    inputs = ((args.manifest, pilot['manifest_file_sha256']), (args.selection, pilot['selection_file_sha256']))
    verify_inputs(inputs)
    data = CifarTrainingData(args.root, args.manifest)
    selection = validate_pilot(json.loads(args.selection.read_text()), data.manifest, data.labels)
    indices = selection['partitions']['train']['indices']
    expected_selection = patch_identity['predecessor']['reference_identity']['selection_sha256']
    if (selection['selection_sha256'] != expected_selection
            or not torch.equal(torch.tensor([data.labels[index] for index in indices]), labels)):
        raise ValueError('Fitting selection or labels differ from the patch-edge study')
    chunks = {source: [] for source in WIDTHS}
    batch_size = protocol['batch_size']
    for start in range(0, len(indices), batch_size):
        batch = indices[start:start + batch_size]
        images, observed = data.read(batch)
        if not torch.equal(observed, labels[start:start + len(batch)]):
            raise ValueError('Observed labels differ from the verified fitting order')
        original = quadrant_patch_statistics(images)
        for seed in protocol['seeds']:
            moved = shuffle_within_quadrants(images, batch, seed=seed)
            shuffled = quadrant_patch_statistics(moved)
            if any(not torch.equal(values, shuffled[source]) for source, values in original.items()):
                raise ValueError(f'Patch statistics changed under shuffle {seed}')
        for source, values in original.items():
            chunks[source].append(values)
    verify_inputs(inputs)
    return {source: torch.cat(parts) for source, parts in chunks.items()}


def prepare_panel(args, *, cache_only=False):
    patch_args = SimpleNamespace(directory=args.patch_directory, edge_directory=args.edge_directory,
                                 reference=args.reference)
    protocol, patch, labels, folds, patch_identity, _ = load_inputs(patch_args, cache_only=True)
    report_path = args.patch_directory / 'audit.json'
    verify_inputs(((report_path, PATCH_REPORT_SHA),))
    prior = json.loads(report_path.read_text())
    if (prior['identity'] != patch_identity or protocol['seeds'] != [3002, 3003, 3004]
            or protocol['alpha'] != .1 or len(labels) != 500 or len(folds.unique()) != 5):
        raise ValueError('Use the declared patch-edge fitting panel and classifier folds')
    _, pilot, _ = load_declaration()
    feature_source = Path(quadrant_patch_statistics.__code__.co_filename)
    identity = dict(protocol_sha256=file_sha(PROTOCOL), extraction_sha256=file_sha(Path(__file__)),
                    feature_code_sha256=file_sha(feature_source), patch_identity=patch_identity,
                    manifest_file_sha256=pilot['manifest_file_sha256'])
    cache = args.directory / 'patch-statistics.pt'
    if not cache.exists():
        if cache_only:
            raise ValueError('Replay requires the original patch statistics cache')
        features = _extract(args, protocol, labels, patch_identity, pilot)
        write_panel(cache, identity, labels, features)
    features = _read_cache(cache, identity, WIDTHS, labels)
    identity['statistics_sha256'] = _digest(_fingerprints(features))
    return protocol, patch, features, labels, folds, identity, prior


def distribution_parser():
    cli = parser()
    cli.description = __doc__
    cli.set_defaults(directory=DIRECTORY)
    cli.add_argument('--transfer-directory', type=Path, default=TRANSFER_DIRECTORY)
    return cli


def verify_destination(args):
    predecessors = (args.root, args.checkpoints, args.reference.parent, args.edge_directory, args.patch_directory,
                    args.transfer_directory)
    if any(args.directory.resolve().is_relative_to(source.resolve()) for source in predecessors):
        raise ValueError('Place results outside the dataset, checkpoints and predecessor caches')


def main():
    cli = distribution_parser()
    cli.add_argument('--cache-only', action='store_true')
    args = cli.parse_args()
    torch.set_num_threads(1)
    try:
        verify_destination(args)
        protocol, _, features, labels, _, identity, _ = prepare_panel(args, cache_only=args.cache_only)
        print(json.dumps(dict(rows=len(labels), seeds=protocol['seeds'],
                              dimensions={source: values.shape[1] for source, values in features.items()},
                              statistics_sha256=identity['statistics_sha256'])))
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        cli.error(str(exc))


if __name__ == '__main__':
    main()
