"""Verify the regional edge report without opening images, checkpoints, or fitting heads."""

import argparse
import json
from pathlib import Path

import torch

from experiments.run_multiblock_edges_20261211 import DEFAULT_DIRECTORY, DEFAULT_REFERENCE, load_panel, score_panel


def run(args):
    output = args.directory / 'audit.json'
    if not output.is_file():
        raise ValueError('Replay requires the original edge audit report')
    expected = json.loads(output.read_text())
    report, fitted = score_panel(args.directory, *load_panel(args, cache_only=True), replay=True)
    if fitted or report != expected:
        raise ValueError('Saved edge heads or score counts differ from the original report')
    return dict(report=str(output), heads_verified=len(report['head_states_sha256']), fitted=fitted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument('--directory', type=Path, default=DEFAULT_DIRECTORY)
    torch.set_num_threads(1)
    try:
        print(json.dumps(run(parser.parse_args())))
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
