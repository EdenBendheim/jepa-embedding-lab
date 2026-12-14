"""Verify the fitting-panel patch edge report without indexing images or fitting."""

import argparse
import json
from pathlib import Path

import torch

from experiments.run_multiblock_patch_edges_20261213 import (
    DEFAULT_REFERENCE, DIRECTORY, EDGE_DIRECTORY, build_report, load_inputs,
)


def run(args):
    path = args.directory / 'audit.json'
    if not path.is_file():
        raise ValueError('Replay requires the original patch edge report')
    expected = json.loads(path.read_text())
    actual, fitted = build_report(args.directory, *load_inputs(args, cache_only=True), replay=True)
    if fitted or actual != expected:
        raise ValueError('Saved patch edge heads or paired counts differ from the original report')
    return dict(report=str(path), heads_verified=len(actual['head_states_sha256']), fitted=fitted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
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
