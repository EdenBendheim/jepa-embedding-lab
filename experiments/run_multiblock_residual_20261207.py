"""Compare regional RGB residuals using the verified December 6 feature cache."""

import argparse
import io
import json
from pathlib import Path

import torch

from experiments.multiblock_audit_panel import _fingerprints
from experiments.multiblock_color_readout import RGB_SOURCE, VIEWS
from experiments.multiblock_color_readout_scoring import ARMS
from experiments.multiblock_regional_residual_scoring import compare_regional_residuals
from experiments.run_multiblock_readout_20261206 import load_declaration as load_readout
from jepa_lab.analysis.spatial_evaluation import stratified_folds
from jepa_lab.compare import write_report
from jepa_lab.objective_run import file_sha
from jepa_lab.probes import _labels, _values
from jepa_lab.variants.multiblock_train import _digest


HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / 'multiblock-residual-protocol-20261207.json'
PREDECESSOR = HERE / 'multiblock-readout-results-20261206.json'
CACHE_LIMIT = 16 * 1024 * 1024


def read_panel(cache, protocol, expected):
    """Verify the declared tensor bytes, labels, and metadata before fitting."""
    with cache.open('rb') as handle:
        payload = handle.read(CACHE_LIMIT + 1)
    if len(payload) > CACHE_LIMIT:
        raise ValueError('Readout cache exceeds the 16 MiB feature limit')
    state = torch.load(io.BytesIO(payload), weights_only=True, map_location='cpu')
    if (not isinstance(state, dict) or state.get('identity') != protocol['readout_identity']
            or not isinstance(state.get('features'), dict) or state['features'].keys() != expected.keys()):
        raise ValueError('Readout cache identity or source set differs')
    labels, features = state['labels'], state['features']
    _labels(labels, protocol['rows'], all_classes=True)
    if _digest(labels.tolist()) != protocol['labels_sha256']:
        raise ValueError('Readout cache label order differs')
    for source, width in expected.items():
        _values(features[source], dimension=width)
        if len(features[source]) != len(labels):
            raise ValueError('Readout feature rows do not match the declared labels')
    fingerprints = _fingerprints(features)
    if fingerprints != state.get('feature_sha256') or _digest(fingerprints) != protocol['features_sha256']:
        raise ValueError('Readout feature values differ from the declared cache')
    return labels, features


def run(cache, output):
    protocol = json.loads(PROTOCOL.read_text())
    if protocol['version'] != 1 or protocol['views'] != list(VIEWS):
        raise ValueError('Use the three declared views')
    if any(file_sha(HERE / name) != sha for name, sha in protocol['experiment_files'].items()):
        raise ValueError('Pinned experiment source differs')
    _, pilot, _ = load_readout()
    predecessor = json.loads(PREDECESSOR.read_text())

    widths = {f'{seed}/{arm}': 4 * pilot['config']['embedding_dim']
              for seed in pilot['seeds'] for arm in ARMS} | {RGB_SOURCE: 24}
    expected = {f'{source}/{view}': width for source, width in widths.items() for view in VIEWS}
    labels, panel = read_panel(cache, protocol, expected)
    folds = stratified_folds(labels, folds=pilot['folds'], seed=pilot['fold_seed'])
    if _digest(folds.tolist()) != protocol['readout_identity']['folds_sha256']:
        raise ValueError('Classifier folds differ from the verified readout')
    if protocol['classifier_alpha'] != pilot['ridge_alpha']:
        raise ValueError('Use the frozen readout classifier penalty')
    views = compare_regional_residuals(
        panel, labels, folds, pilot['seeds'], projection_alpha=protocol['projection_alpha'],
        classifier_alpha=protocol['classifier_alpha'])
    prior_rgb = predecessor['mean_accuracy'][RGB_SOURCE]
    for view in VIEWS:
        original_key = 'original_head' if view == 'original' else 'same_view_head'
        recovered_accuracy = views[view]['linear_to_quadratic_rgb']['baseline_correct'] / len(labels)
        if recovered_accuracy != prior_rgb[view][original_key]:
            raise ValueError(f'December 6 regional RGB accuracy differs for {view}')
    report = dict(protocol_sha256=file_sha(PROTOCOL), readout_identity=protocol['readout_identity'],
                  features_sha256=protocol['features_sha256'], partition='train', rows=len(labels),
                  projection_alpha=protocol['projection_alpha'], classifier_alpha=protocol['classifier_alpha'],
                  linear_rgb_counts_reproduced=True, views=views)
    if output.exists():
        if json.loads(output.read_text()) != report:
            raise ValueError('Existing output differs from the reproduced report')
    else:
        write_report(output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=Path('runs/multiblock-readout-20261206/readouts.pt'))
    parser.add_argument('--output', type=Path, default=Path('runs/multiblock-residual-20261207/audit.json'))
    args = parser.parse_args()
    torch.set_num_threads(1)
    try:
        report = run(args.cache, args.output)
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(dict(report=str(args.output), rows=report['rows'])))


if __name__ == '__main__':
    main()
