"""Compare interior and boundary edge statistics on frozen CIFAR fitting folds."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from experiments.multiblock_audit_panel import _fingerprints, _read_cache
from experiments.multiblock_color_readout import RGB_SOURCE
from experiments.multiblock_edge_heads import EdgeFoldHeads
from experiments.multiblock_edge_scoring import RGB_EDGES
from experiments.multiblock_patch_edge_effects import summarize_patch_effects
from experiments.multiblock_patch_edge_panel import SOURCES, extract_patch_panel, verify_patch_panel, view_names
from experiments.multiblock_patch_edge_scoring import patch_readout_features, score_patch_readouts
from experiments.run_multiblock_caliper_20261201 import verify_inputs
from experiments.run_multiblock_edges_20261211 import DEFAULT_DIRECTORY as EDGE_DIRECTORY, DEFAULT_REFERENCE, load_panel
from experiments.run_multiblock_readout_20261206 import write_panel
from jepa_lab.compare import write_report
from jepa_lab.objective_run import file_sha
from jepa_lab.selection import validate_pilot
from jepa_lab.variants.cifar_batches import CifarTrainingData
from jepa_lab.variants.multiblock_train import _digest


HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / 'multiblock-patch-edges-protocol-20261213.json'
DIRECTORY = Path('runs/multiblock-patch-edges-20261213')


def verify_predecessor(results, previous, first_shuffle):
    """Reproduce the full December 11 RGB and RGB-plus-edges comparisons."""
    for source in (RGB_SOURCE, RGB_EDGES):
        earlier = previous['frozen']['sources'][source]
        current = results[source]
        shuffle = current['shuffles'][first_shuffle]
        if (current['original'] != earlier['original'] or shuffle['refit'] != earlier['shuffled_refit']
                or any(shuffle[name] != earlier[name] for name in ('transfer_vs_original', 'refit_vs_transfer'))):
            raise ValueError(f'December 11 readout differs for {source}')


def _extract(args, protocol, pilot, prior_identity, reference, labels):
    pins = ((args.manifest, pilot['manifest_file_sha256']), (args.selection, pilot['selection_file_sha256']))
    verify_inputs(pins)
    data = CifarTrainingData(args.root, args.manifest)
    selected = validate_pilot(json.loads(args.selection.read_text()), data.manifest, data.labels)
    indices = selected['partitions']['train']['indices']
    if (selected['selection_sha256'] != prior_identity['reference_identity']['selection_sha256']
            or not torch.equal(torch.tensor([data.labels[index] for index in indices]), labels)):
        raise ValueError('Selected rows differ from the verified fitting cache')
    return extract_patch_panel(data, indices, reference, protocol['seeds'], batch_size=protocol['batch_size'])


def load_inputs(args, *, cache_only=False):
    protocol = json.loads(PROTOCOL.read_text())
    views = view_names(protocol['seeds'])
    if protocol['version'] != 1 or protocol['batch_size'] != 16:
        raise ValueError('Use the declared fitting protocol')
    if any(file_sha(HERE / name) != sha for name, sha in protocol['experiment_files'].items()):
        raise ValueError('Pinned patch edge experiment source differs')
    reference, labels, folds, prior_identity, pilot, _ = load_panel(
        SimpleNamespace(directory=args.edge_directory, reference=args.reference), cache_only=True)
    prior_path = args.edge_directory / 'audit.json'
    if (prior_identity['features_sha256'] != protocol['edge_features_sha256']
            or file_sha(prior_path) != protocol['edge_report_sha256']
            or pilot['ridge_alpha'] != protocol['alpha'] or protocol['seeds'][0] != prior_identity['shuffle_seed']):
        raise ValueError('Use the exact December 11 features, report, and fixed classifier penalty')
    identity = dict(protocol_sha256=file_sha(PROTOCOL), predecessor=prior_identity,
                    manifest_file_sha256=pilot['manifest_file_sha256'], partition='train', rows=len(labels))
    cache = args.directory / 'features.pt'
    if not cache.exists():
        if cache_only:
            raise ValueError('Replay requires the original patch edge feature cache')
        panel = _extract(args, protocol, pilot, prior_identity, reference, labels)
        write_panel(cache, identity, labels, panel)
    expected = {f'{source}/{view}': 24 for source in SOURCES for view in views}
    panel = _read_cache(cache, identity, expected, labels)
    verify_patch_panel(panel, reference, protocol['seeds'])
    identity['features_sha256'] = _digest(_fingerprints(panel))
    return protocol, panel, labels, folds, identity, json.loads(prior_path.read_text())


def build_report(directory, protocol, panel, labels, folds, identity, previous, *, replay=False):
    seeds, alpha = protocol['seeds'], protocol['alpha']
    features = patch_readout_features(panel, seeds)
    heads = EdgeFoldHeads(directory / 'heads', features, labels, folds, identity, replay=replay)
    results, predictions = score_patch_readouts(features, labels, folds, seeds, alpha=alpha, head_provider=heads)
    verify_predecessor(results, previous, view_names(seeds)[1])
    report = dict(identity=identity, seeds=seeds, alpha=alpha, predecessor_reproduced=True, sources=results,
                  paired=summarize_patch_effects(labels, predictions, seeds), head_states_sha256=heads.states)
    return report, heads.fitted


def run(args):
    if any(args.directory.resolve().is_relative_to(path.resolve()) for path in (
            args.root, args.edge_directory, args.reference.parent)):
        raise ValueError('Choose a different output directory outside input data and caches')
    report, fitted = build_report(args.directory, *load_inputs(args))
    output = args.directory / 'audit.json'
    if output.exists():
        if json.loads(output.read_text()) != report:
            raise ValueError('Existing patch edge report differs from the reproduced scores')
    else:
        write_report(output, report)
    return dict(report=str(output), heads=len(report['head_states_sha256']), fitted=fitted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('data/cifar-10-batches-bin'))
    parser.add_argument('--manifest', type=Path, default=Path('runs/cifar10-manifest.json'))
    parser.add_argument('--selection', type=Path, default=Path('runs/pilot-selection-20261009.json'))
    parser.add_argument('--reference', type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument('--edge-directory', type=Path, default=EDGE_DIRECTORY)
    parser.add_argument('--directory', type=Path, default=DIRECTORY)
    torch.set_num_threads(1)
    try:
        print(json.dumps(run(parser.parse_args())))
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
