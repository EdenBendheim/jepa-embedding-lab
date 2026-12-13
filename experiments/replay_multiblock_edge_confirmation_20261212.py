"""Reproduce reserved validation scores without dataset or checkpoint access."""

import argparse
import json
from pathlib import Path

import torch

from experiments.evaluate_multiblock_edge_confirmation_20261212 import build_report, observation_identity, raw_widths
from experiments.multiblock_edge_comparison import encoder_sources
from experiments.multiblock_edge_confirmation_heads import fit_context, load_locked_heads
from experiments.prepare_multiblock_edge_confirmation_20261212 import (
    DEFAULT_REFERENCE, DIRECTORY, EDGE_DIRECTORY, load_fitting,
)
from experiments.run_multiblock_residual_20261207 import read_panel
from jepa_lab.ridge import RidgeConfig


def run(args):
    settings, fitting, fit_labels, fitting_identity, pilot, _ = load_fitting(args)
    context = fit_context(fitting, fit_labels, fitting_identity, RidgeConfig(settings['alpha']))
    heads = load_locked_heads(args.directory, context)
    identity = observation_identity(args.directory, fitting_identity)
    original = json.loads((args.directory / 'validation.json').read_text())
    rows = 10 * settings['validation_per_class']
    if original['identity'] != identity or original['rows'] != rows:
        raise ValueError('Saved validation report differs from the exposure identity or balance')
    declaration = dict(readout_identity=identity, rows=rows,
                       labels_sha256=original['labels_sha256'], features_sha256=original['features_sha256'])
    labels, raw = read_panel(args.directory / 'validation-features.pt', declaration,
                             raw_widths(fitting, encoder_sources(pilot['seeds'])))
    if labels.bincount(minlength=10).tolist() != [settings['validation_per_class']] * 10:
        raise ValueError('Saved validation labels differ from the declared class balance')
    if build_report(raw, labels, heads, pilot['seeds'], identity) != original:
        raise ValueError('Validation replay differs from the saved paired counts')
    return dict(rows=rows, heads_verified=len(heads), fits=0, encoder_calls=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=DIRECTORY)
    parser.add_argument('--reference', type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument('--edge-directory', type=Path, default=EDGE_DIRECTORY)
    torch.set_num_threads(1)
    try:
        print(json.dumps(run(parser.parse_args())))
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
